// Package imagoronnx adds ONNX Runtime face and object detection to imagor.
//
// Usage in a custom server binary:
//
//	config.CreateServer(os.Args[1:],
//	    vipsconfig.WithVips,
//	    imagoronnx.WithONNX, // must be listed after WithVips
//	    awsconfig.WithAWS,
//	    gcloudconfig.WithGCloud,
//	)
package imagoronnx

import (
	"flag"

	"github.com/cshum/imagor"
	"go.uber.org/zap"
)

// WithONNX is a config.Option that registers ONNX face and object detector
// flags and wires enabled detectors into any imagor.DetectorAdder processor
// (such as vipsprocessor.Processor).
//
// It must be listed after vipsconfig.WithVips in config.CreateServer so the
// processor already exists in app.Processors when this option runs.
func WithONNX(fs *flag.FlagSet, cb func() (*zap.Logger, bool)) imagor.Option {
	faceDetector := fs.Bool("onnx-face-detector", false,
		"enable ONNX YuNet face detection")
	faceModel := fs.String("onnx-face-model", "",
		"optional path to a custom YuNet ONNX model file (enables face detection; defaults to embedded YuNet)")
	faceScoreThreshold := fs.Float64("onnx-face-score-threshold", 0.6,
		"minimum face detection confidence score in [0, 1]")
	faceIoUThreshold := fs.Float64("onnx-face-iou-threshold", 0.3,
		"intersection-over-union threshold for face NMS")

	objectModel := fs.String("onnx-object-model", "",
		"path to an RT-DETR or D-FINE ONNX object detection model")
	objectLabels := fs.String("onnx-object-labels", "",
		"optional path to a newline-delimited class labels file (defaults to COCO-80)")
	objectInputSize := fs.Int("onnx-object-input-size", 0,
		"square input size in pixels for the object detection model (0 auto-detects from model or defaults to 640)")
	objectScoreThreshold := fs.Float64("onnx-object-score-threshold", 0.5,
		"minimum object detection confidence score in [0, 1]")
	objectClasses := fs.String("onnx-object-classes", "",
		"optional comma-separated class name allowlist for object detection")

	threads := fs.Int("onnx-threads", 1,
		"ONNX Runtime intra-op thread count per session")
	cacheSize := fs.Int("onnx-cache-size", 0,
		"detection result cache size in entries per detector (0 disables caching)")
	cacheTTL := fs.Duration("onnx-cache-ttl", 0,
		"detection result cache TTL (0 means no expiry)")

	logger, isDebug := cb()

	sharedOpts := []Option{
		WithLogger(logger),
		WithDebug(isDebug),
		WithThreads(*threads),
		WithCacheSize(*cacheSize),
		WithCacheTTL(*cacheTTL),
	}

	var detectors []imagor.Detector
	if *faceDetector || *faceModel != "" {
		faceModelCfg := NewYuNetModel(
			WithYuNetScoreThreshold(*faceScoreThreshold),
			WithYuNetIoUThreshold(*faceIoUThreshold),
		)
		opts := append([]Option{}, sharedOpts...)
		if *faceModel != "" {
			opts = append(opts, WithModelPath(*faceModel))
		} else {
			opts = append(opts, WithModelBytes(defaultYuNetModel))
		}
		detectors = append(detectors, NewDetector(faceModelCfg, opts...))
	}

	if *objectModel != "" {
		modelOpts := []RTDETROption{
			WithRTDETRScoreThreshold(*objectScoreThreshold),
		}
		if *objectInputSize > 0 {
			modelOpts = append(modelOpts, WithRTDETRInputSize(*objectInputSize))
		}
		if *objectLabels != "" {
			modelOpts = append(modelOpts, WithRTDETRLabelsFile(*objectLabels))
		}
		if *objectClasses != "" {
			modelOpts = append(modelOpts, WithRTDETRClasses(*objectClasses))
		}
		opts := append([]Option{WithModelPath(*objectModel)}, sharedOpts...)
		detectors = append(detectors, NewDetector(NewRTDETRModel(modelOpts...), opts...))
	}

	return imagor.WithDetectors(detectors...)
}
