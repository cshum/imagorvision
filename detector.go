package imagorvision

import (
	"context"
	"errors"
	"slices"
	"time"

	"github.com/cshum/imagor"
	"go.uber.org/zap"
)

// ErrNotStarted is returned when Detect or Annotate is called before Startup or after Shutdown.
var ErrNotStarted = errors.New("imagorvision: not started")

// Detector implements imagor.Detector using an ONNX Runtime session and a Model
// adapter for pre/post-processing.
type Detector struct {
	runner sessionRunner[[]imagor.DetectorRegion]
	model  Model
}

// NewDetector creates a Detector for model. The ONNX Runtime session is loaded
// lazily during Startup.
func NewDetector(model Model, opts ...Option) *Detector {
	return &Detector{
		runner: sessionRunner[[]imagor.DetectorRegion]{
			sessionConfig: newSessionConfig(opts...),
		},
		model: model,
	}
}

// NewYuNetDetector creates a face Detector backed by the embedded YuNet model
// (models/face_detection_yunet_2023mar.onnx) with default YuNet parameters.
// Pass WithModelPath to override the embedded model with an external file, or
// use NewDetector(NewYuNetModel(...), ...) to customize model options.
func NewYuNetDetector(opts ...Option) *Detector {
	return NewDetector(NewYuNetModel(), opts...)
}

// NewObjectDetector creates an object Detector for an ONNX model (RT-DETR,
// D-FINE, YOLOX, YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, or YOLOv10) with
// automatic architecture detection and default object parameters. Use
// NewDetector(NewObjectModel(...), WithModelPath(modelPath), ...) to customize
// model options.
func NewObjectDetector(modelPath string, opts ...Option) *Detector {
	allOpts := make([]Option, 0, len(opts)+1)
	allOpts = append(allOpts, WithModelPath(modelPath))
	allOpts = append(allOpts, opts...)
	return NewDetector(NewObjectModel(), allOpts...)
}

// Startup initializes the ONNX Runtime session and optional result cache.
// Calling Startup on an already started Detector is a no-op.
func (d *Detector) Startup(_ context.Context) error {
	return d.runner.startup(d.model, nil, "vision detector initialized")
}

// Shutdown closes the ONNX Runtime session and result cache. It is safe to
// call multiple times or before Startup.
func (d *Detector) Shutdown(_ context.Context) error {
	return d.runner.shutdown()
}

// Detect implements imagor.Detector.
func (d *Detector) Detect(ctx context.Context, imagePath string, blob *imagor.Blob) (regions []imagor.DetectorRegion, err error) {
	frame0, width, height, bands, ok := extractMemoryFrame0(blob)
	if !ok {
		return nil, nil
	}

	if d.runner.debug {
		start := time.Now()
		defer func() {
			d.runner.logger.Debug("vision detect",
				zap.Int("width", width),
				zap.Int("height", height),
				zap.Int("regions", len(regions)),
				zap.Duration("took", time.Since(start)),
				zap.Error(err),
			)
		}()
	}

	d.runner.mu.RLock()
	defer d.runner.mu.RUnlock()

	if d.runner.session == nil {
		return nil, ErrNotStarted
	}
	if d.runner.cache != nil && imagePath != "" {
		if cached, hit := d.runner.cache.Get(imagePath); hit {
			return slices.Clone(cached), nil
		}
	}

	inputs, meta, err := d.model.Prepare(frame0, width, height, bands)
	if err != nil {
		return nil, err
	}
	outputs, err := d.runner.session.Run(ctx, inputs, d.model.OutputNames())
	if err != nil {
		return nil, err
	}
	raw, err := d.model.Decode(outputs, meta)
	if err != nil {
		return nil, err
	}
	regions = sanitizeRegions(raw)

	if d.runner.cache != nil && imagePath != "" {
		d.runner.cacheSet(imagePath, slices.Clone(regions))
	}
	return regions, nil
}

func sanitizeRegions(raw []imagor.DetectorRegion) []imagor.DetectorRegion {
	if len(raw) == 0 {
		return nil
	}
	out := raw[:0]
	for _, r := range raw {
		if region, ok := normalizeRegion(r.Left, r.Top, r.Right, r.Bottom, r.Score, r.Name); ok {
			out = append(out, region)
		}
	}
	if len(out) == 0 {
		return nil
	}
	return out
}
