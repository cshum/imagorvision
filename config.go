// Package imagorvision adds ONNX Runtime face and object detection to imagor.
//
// Usage in a custom server binary:
//
//	config.CreateServer(os.Args[1:],
//	    vipsconfig.WithVips,
//	    imagorvision.WithVision, // must be listed after WithVips
//	    awsconfig.WithAWS,
//	    gcloudconfig.WithGCloud,
//	)
package imagorvision

import (
	"flag"
	"fmt"
	"strings"

	"github.com/cshum/imagor"
	"go.uber.org/zap"
)

var supportedObjectTypes = []string{
	"auto", "rtdetr", "dfine", "yolox", "yolov8", "yolov9", "yolo11", "yolo12", "yolov5", "yolov10",
}

// WithVision is a config.Option that registers ONNX face and object detector
// flags and wires enabled detectors into any imagor.DetectorAdder processor
// (such as vipsprocessor.Processor).
//
// It must be listed after vipsconfig.WithVips in config.CreateServer so the
// processor already exists in app.Processors when this option runs.
func WithVision(fs *flag.FlagSet, cb func() (*zap.Logger, bool)) imagor.Option {
	faceDetector := fs.Bool("vision-face-detector", true,
		"enable ONNX YuNet face detection (use -vision-face-detector=false to disable)")
	faceModel := fs.String("vision-face-model", "",
		"optional path to a custom YuNet ONNX model file (defaults to embedded YuNet when face detection is enabled)")
	faceScoreThreshold := fs.Float64("vision-face-score-threshold", 0.6,
		"minimum face detection confidence score in [0, 1]")
	faceIoUThreshold := fs.Float64("vision-face-iou-threshold", 0.3,
		"intersection-over-union threshold for face NMS")

	objectModel := fs.String("vision-object-model", "",
		"path to an ONNX object detection model (RT-DETR, D-FINE, YOLOX, YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, or YOLOv10)")
	objectType := fs.String("vision-object-type", "auto",
		fmt.Sprintf("object detection model architecture (%s)", strings.Join(supportedObjectTypes, ", ")))
	objectLabels := fs.String("vision-object-labels", "",
		"optional path to a newline-delimited class labels file (defaults to COCO-80)")
	objectInputSize := fs.Int("vision-object-input-size", 0,
		"square input size in pixels for the object detection model (0 auto-detects from model or defaults to 640)")
	objectScoreThreshold := fs.Float64("vision-object-score-threshold", -1,
		"minimum object detection confidence score in [0, 1] (-1 auto-selects 0.5 for RT-DETR/D-FINE, 0.25 for YOLO)")
	objectIoUThreshold := fs.Float64("vision-object-iou-threshold", 0.45,
		"intersection-over-union threshold for YOLO object NMS in [0, 1]")
	objectClasses := fs.String("vision-object-classes", "",
		"optional comma-separated class name allowlist for object detection")

	threads := fs.Int("vision-threads", 1,
		"ONNX Runtime intra-op thread count per session")
	cacheSize := fs.Int("vision-cache-size", 0,
		"detection result cache size in entries per detector (0 disables caching)")
	cacheTTL := fs.Duration("vision-cache-ttl", 0,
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
	if *faceDetector {
		faceModelCfg := NewYuNetModel(
			WithYuNetScoreThreshold(*faceScoreThreshold),
			WithYuNetIoUThreshold(*faceIoUThreshold),
		)
		opts := append([]Option{}, sharedOpts...)
		if *faceModel != "" {
			opts = append(opts, WithModelPath(*faceModel))
		}
		detectors = append(detectors, NewDetector(faceModelCfg, opts...))
	}

	if *objectModel != "" {
		objType, err := parseObjectType(*objectType)
		objOpts := []ObjectOption{
			WithObjectType(objType),
			WithObjectIoUThreshold(*objectIoUThreshold),
		}
		if *objectInputSize > 0 {
			objOpts = append(objOpts, WithObjectInputSize(*objectInputSize))
		}
		if *objectScoreThreshold >= 0 {
			objOpts = append(objOpts, WithObjectScoreThreshold(*objectScoreThreshold))
		}
		if *objectLabels != "" {
			objOpts = append(objOpts, WithObjectLabelsFile(*objectLabels))
		}
		if *objectClasses != "" {
			objOpts = append(objOpts, WithObjectClasses(*objectClasses))
		}
		opts := append([]Option{WithModelPath(*objectModel)}, sharedOpts...)
		if err != nil {
			opts = append(opts, withInitError(err))
		}
		detectors = append(detectors, NewDetector(NewObjectModel(objOpts...), opts...))
	}

	return imagor.WithDetectors(detectors...)
}

func parseObjectType(raw string) (ObjectType, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "auto":
		return ObjectAuto, nil
	case "rtdetr", "dfine":
		return ObjectRTDETR, nil
	case "yolox":
		return ObjectYOLOX, nil
	case "yolov8", "yolov9", "yolo11", "yolo12":
		return ObjectYOLOv8, nil
	case "yolov5":
		return ObjectYOLOv5, nil
	case "yolov10":
		return ObjectYOLOv10, nil
	default:
		return ObjectAuto, newInvalidObjectTypeError(raw)
	}
}

func newInvalidObjectTypeError(raw string) error {
	return fmt.Errorf(
		"imagorvision: unsupported -vision-object-type %q (supported: %s)",
		raw,
		strings.Join(supportedObjectTypes, ", "),
	)
}
