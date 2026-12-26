package imagorvision

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/dgraph-io/ristretto/v2"
	"go.uber.org/zap"
)

// ErrNotStarted is returned when Detect is called before Startup or after Shutdown.
var ErrNotStarted = errors.New("imagorvision: detector not started")

// Detector implements imagor.Detector using an ONNX Runtime session and a Model
// adapter for pre/post-processing.
type Detector struct {
	mu             sync.RWMutex
	model          Model
	modelPath      string
	modelBytes     []byte
	intraOpThreads int
	interOpThreads int
	cacheSize      int
	cacheTTL       time.Duration
	session        *ort.Session
	cache          *ristretto.Cache[string, []imagor.DetectorRegion]
	logger         *zap.Logger
	debug          bool
}

// NewDetector creates a Detector for model. The ONNX Runtime session is loaded
// lazily during Startup.
func NewDetector(model Model, opts ...Option) *Detector {
	d := &Detector{
		model:          model,
		intraOpThreads: 1,
		interOpThreads: 1,
		logger:         zap.NewNop(),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(d)
		}
	}
	return d
}

// NewYuNetDetector creates a face Detector backed by the embedded YuNet model
// (models/face_detection_yunet_2023mar.onnx) with default YuNet parameters.
// Pass WithModelPath to override the embedded model with an external file, or
// use NewDetector(NewYuNetModel(...), WithModelBytes(DefaultYuNetModelBytes()), ...)
// to customize model options.
func NewYuNetDetector(opts ...Option) *Detector {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelBytes(defaultYuNetModel))
	allOpts = append(allOpts, opts...)
	return NewDetector(NewYuNetModel(), allOpts...)
}

// NewRTDETRDetector creates an object Detector for an RT-DETR or D-FINE ONNX
// model with default RT-DETR parameters. Use NewDetector(NewRTDETRModel(...),
// WithModelPath(modelPath), ...) to customize model options.
func NewRTDETRDetector(modelPath string, opts ...Option) *Detector {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelPath(modelPath))
	allOpts = append(allOpts, opts...)
	return NewDetector(NewRTDETRModel(), allOpts...)
}

// NewYOLODetector creates an object Detector for a YOLO ONNX model
// (YOLOX, YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, or YOLOv10) with automatic
// variant detection and default YOLO parameters. Use NewDetector(NewYOLOModel(...),
// WithModelPath(modelPath), ...) to customize model options.
func NewYOLODetector(modelPath string, opts ...Option) *Detector {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelPath(modelPath))
	allOpts = append(allOpts, opts...)
	return NewDetector(NewYOLOModel(), allOpts...)
}

// Startup initializes the ONNX Runtime session and optional result cache.
// Calling Startup on an already started Detector is a no-op.
func (d *Detector) Startup(_ context.Context) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	if d.session != nil {
		return nil
	}
	if d.model == nil {
		return errors.New("imagorvision: model is nil")
	}
	if invalid, ok := d.model.(*invalidObjectModel); ok {
		return invalid.err
	}

	sessOpts := ort.SessionOptions{
		IntraOpThreads: d.intraOpThreads,
		InterOpThreads: d.interOpThreads,
	}

	var (
		sess *ort.Session
		err  error
	)
	switch {
	case d.modelPath != "":
		sess, err = ort.NewSessionFromFile(d.modelPath, sessOpts)
	case len(d.modelBytes) > 0:
		sess, err = ort.NewSessionFromBytes(d.modelBytes, sessOpts)
	default:
		return errors.New("imagorvision: neither model path nor model bytes configured")
	}
	if err != nil {
		return err
	}

	if cfg, ok := d.model.(ModelConfigurator); ok {
		info := SessionInfo{
			InputNames:   sess.InputNames(),
			InputShapes:  sess.InputShapes(),
			OutputNames:  sess.OutputNames(),
			OutputShapes: sess.OutputShapes(),
		}
		if err := cfg.Configure(info); err != nil {
			_ = sess.Close()
			return err
		}
	}

	var cache *ristretto.Cache[string, []imagor.DetectorRegion]
	if d.cacheSize > 0 {
		cache, err = ristretto.NewCache(&ristretto.Config[string, []imagor.DetectorRegion]{
			NumCounters:        int64(d.cacheSize) * 10,
			MaxCost:            int64(d.cacheSize),
			BufferItems:        64,
			IgnoreInternalCost: true,
		})
		if err != nil {
			_ = sess.Close()
			return fmt.Errorf("imagorvision: init cache: %w", err)
		}
	}

	d.session = sess
	d.cache = cache
	d.logger.Debug("vision detector initialized",
		zap.String("model_path", d.modelPath),
		zap.Int("intra_op_threads", d.intraOpThreads),
		zap.Int("inter_op_threads", d.interOpThreads),
	)
	return nil
}

// Shutdown closes the ONNX Runtime session and result cache. It is safe to
// call multiple times or before Startup.
func (d *Detector) Shutdown(_ context.Context) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	if d.cache != nil {
		d.cache.Close()
		d.cache = nil
	}
	if d.session != nil {
		err := d.session.Close()
		d.session = nil
		return err
	}
	return nil
}

// Detect implements imagor.Detector.
func (d *Detector) Detect(ctx context.Context, imagePath string, blob *imagor.Blob) (regions []imagor.DetectorRegion, err error) {
	if blob == nil {
		return nil, nil
	}
	buf, width, height, bands, ok := blob.Memory()
	expectedLen, valid := pixelBufferLen(width, height, bands)
	if !ok || !valid || len(buf) != expectedLen {
		return nil, nil
	}

	if d.debug {
		start := time.Now()
		defer func() {
			d.logger.Debug("vision detect",
				zap.Int("width", width),
				zap.Int("height", height),
				zap.Int("regions", len(regions)),
				zap.Duration("took", time.Since(start)),
				zap.Error(err),
			)
		}()
	}

	d.mu.RLock()
	defer d.mu.RUnlock()

	if d.session == nil {
		return nil, ErrNotStarted
	}
	if d.cache != nil && imagePath != "" {
		if cached, hit := d.cache.Get(imagePath); hit {
			return slices.Clone(cached), nil
		}
	}

	inputs, meta, err := d.model.Prepare(buf, width, height, bands)
	if err != nil {
		return nil, err
	}
	outputs, err := d.session.Run(ctx, inputs, d.model.OutputNames())
	if err != nil {
		return nil, err
	}
	raw, err := d.model.Decode(outputs, meta)
	if err != nil {
		return nil, err
	}
	regions = sanitizeRegions(raw)

	if d.cache != nil && imagePath != "" {
		stored := slices.Clone(regions)
		if d.cacheTTL > 0 {
			d.cache.SetWithTTL(imagePath, stored, 1, d.cacheTTL)
		} else {
			d.cache.Set(imagePath, stored, 1)
		}
		d.cache.Wait()
	}
	return regions, nil
}

func sanitizeRegions(raw []imagor.DetectorRegion) []imagor.DetectorRegion {
	if len(raw) == 0 {
		return nil
	}
	out := make([]imagor.DetectorRegion, 0, len(raw))
	for _, r := range raw {
		if region, ok := normalizeRegion(r.Left, r.Top, r.Right, r.Bottom, r.Score, r.Name); ok {
			out = append(out, region)
		}
	}
	return out
}
