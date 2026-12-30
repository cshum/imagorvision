package imagorvision

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"go.uber.org/zap"
)

var (
	_ imagor.MetadataAnnotator        = (*Annotator)(nil)
	_ imagor.MetadataAnnotatorMaxSide = (*Annotator)(nil)
)

// AnnotatorModel defines the pure Go preprocessing and postprocessing logic for
// an ONNX metadata annotation model, separated from cgo session management in
// Annotator.
type AnnotatorModel interface {
	// Prepare converts row-major sRGB/sRGBA pixels and filter args into model
	// input tensors plus optional opaque per-request state passed to Decode.
	Prepare(pixels []byte, width, height, bands int, args string) ([]ort.Tensor, any, error)
	// OutputNames returns the ONNX output tensor names to fetch during inference.
	OutputNames() []string
	// Decode converts raw ONNX output tensors and Prepare state into a
	// JSON-serializable annotation value. Values containing mutable slices,
	// maps, or pointers should implement Clone() any so cached entries stay
	// isolated from caller mutations.
	Decode(outputs []ort.Tensor, state any) (any, error)
}

// Annotator implements imagor.MetadataAnnotator using an ONNX Runtime session
// and an AnnotatorModel adapter for pre/post-processing.
type Annotator struct {
	runner sessionRunner[any]
	name   string
	model  AnnotatorModel
}

// NewAnnotator creates an Annotator with filter name and model. The ONNX
// Runtime session is loaded lazily during Startup.
func NewAnnotator(name string, model AnnotatorModel, opts ...Option) *Annotator {
	return &Annotator{
		runner: sessionRunner[any]{
			sessionConfig: newSessionConfig(opts...),
		},
		name:  name,
		model: model,
	}
}

// NewEmbedAnnotator creates an "embed" Annotator backed by EmbedModel with
// default settings. Pass WithModelBytes or use
// NewAnnotator("embed", NewEmbedModel(...), ...) to customize model options.
func NewEmbedAnnotator(modelPath string, opts ...Option) *Annotator {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelPath(modelPath))
	allOpts = append(allOpts, opts...)
	return NewAnnotator("embed", NewEmbedModel(), allOpts...)
}

// NewClassifyAnnotator creates a "classify" Annotator backed by ClassifyModel
// with default settings. Pass WithModelBytes or use
// NewAnnotator("classify", NewClassifyModel(...), ...) to customize model options.
func NewClassifyAnnotator(modelPath string, opts ...Option) *Annotator {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelPath(modelPath))
	allOpts = append(allOpts, opts...)
	return NewAnnotator("classify", NewClassifyModel(), allOpts...)
}

// Name returns the filter name handled by this Annotator.
func (a *Annotator) Name() string {
	return a.name
}

// MaxSide implements imagor.MetadataAnnotatorMaxSide. It delegates to the
// underlying AnnotatorModel if it implements imagor.MetadataAnnotatorMaxSide
// (such as EmbedModel and ClassifyModel), and returns 0 (full size) otherwise.
func (a *Annotator) MaxSide() int {
	a.runner.mu.RLock()
	defer a.runner.mu.RUnlock()
	if isNilInterface(a.model) {
		return 0
	}
	if s, ok := a.model.(imagor.MetadataAnnotatorMaxSide); ok {
		return s.MaxSide()
	}
	return 0
}

// Startup initializes the ONNX Runtime session and optional content-hashed
// result cache. Calling Startup on an already started Annotator is a no-op.
func (a *Annotator) Startup(_ context.Context) error {
	if !isValidAnnotatorName(a.name) {
		return fmt.Errorf("imagorvision: invalid annotator name %q", a.name)
	}
	return a.runner.startup(a.model, "vision annotator initialized", zap.String("name", a.name))
}

// Shutdown closes the ONNX Runtime session and result cache. It is safe to
// call multiple times or before Startup.
func (a *Annotator) Shutdown(_ context.Context) error {
	return a.runner.shutdown()
}

// Annotate implements imagor.MetadataAnnotator.
func (a *Annotator) Annotate(ctx context.Context, _ string, blob *imagor.Blob, args string) (val any, err error) {
	frame0, width, height, bands, ok := extractMemoryFrame0(blob)
	if !ok {
		return nil, nil
	}

	if a.runner.debug {
		start := time.Now()
		defer func() {
			a.runner.logger.Debug("vision annotate",
				zap.String("name", a.name),
				zap.Int("width", width),
				zap.Int("height", height),
				zap.Duration("took", time.Since(start)),
				zap.Error(err),
			)
		}()
	}

	a.runner.mu.RLock()
	defer a.runner.mu.RUnlock()

	if a.runner.session == nil {
		return nil, ErrNotStarted
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	cacheArgs := args
	if canon, ok := a.model.(annotatorArgsCanonicalizer); ok {
		var err error
		cacheArgs, err = canon.canonicalArgs(args)
		if err != nil {
			return nil, err
		}
	}

	var cacheKey string
	if a.runner.cache != nil {
		cacheKey = annotationCacheKey(width, height, bands, cacheArgs, frame0)
		if cached, hit := a.runner.cache.Get(cacheKey); hit {
			return cloneAnnotationValue(cached), nil
		}
	}

	inputs, state, err := a.model.Prepare(frame0, width, height, bands, args)
	if err != nil {
		return nil, err
	}
	outputs, err := a.runner.session.Run(ctx, inputs, a.model.OutputNames())
	if err != nil {
		return nil, err
	}
	val, err = a.model.Decode(outputs, state)
	if err != nil {
		return nil, err
	}

	if a.runner.cache != nil && val != nil {
		a.runner.cacheSet(cacheKey, cloneAnnotationValue(val))
	}
	return val, nil
}

func isValidAnnotatorName(name string) bool {
	if name == "" {
		return false
	}
	for _, r := range name {
		if unicode.IsSpace(r) || unicode.IsControl(r) || strings.ContainsRune(":()/,", r) {
			return false
		}
	}
	return true
}

func annotationCacheKey(width, height, bands int, args string, pixels []byte) string {
	h := sha256.New()
	var hdr [32]byte
	binary.LittleEndian.PutUint64(hdr[0:8], uint64(width))
	binary.LittleEndian.PutUint64(hdr[8:16], uint64(height))
	binary.LittleEndian.PutUint64(hdr[16:24], uint64(bands))
	binary.LittleEndian.PutUint64(hdr[24:32], uint64(len(args)))
	_, _ = h.Write(hdr[:])
	_, _ = h.Write([]byte(args))
	_, _ = h.Write(pixels)
	var sum [sha256.Size]byte
	h.Sum(sum[:0])
	return string(sum[:])
}

type annotatorArgsCanonicalizer interface {
	canonicalArgs(args string) (string, error)
}

type valueCloner interface {
	Clone() any
}

func cloneAnnotationValue(v any) any {
	switch x := v.(type) {
	case EmbedResult:
		return EmbedResult{
			Dimensions: x.Dimensions,
			Values:     slices.Clone(x.Values),
		}
	case *EmbedResult:
		if x == nil {
			return (*EmbedResult)(nil)
		}
		cp := EmbedResult{
			Dimensions: x.Dimensions,
			Values:     slices.Clone(x.Values),
		}
		return &cp
	case []ClassifyPrediction:
		return slices.Clone(x)
	case valueCloner:
		if rv := reflect.ValueOf(x); rv.Kind() == reflect.Pointer && rv.IsNil() {
			return v
		}
		return x.Clone()
	default:
		return v
	}
}
