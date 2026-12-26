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
	"github.com/cshum/imagorvision/ort"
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
	faceDetector := fs.Bool("vision-face-detector", false,
		"enable ONNX YuNet face detection")
	faceModel := fs.String("vision-face-model", "",
		"optional path to a custom YuNet ONNX model file (enables face detection; defaults to embedded YuNet)")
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
	objectScoreThreshold := fs.Float64("vision-object-score-threshold", 0.5,
		"minimum object detection confidence score in [0, 1]")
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
		objModel := buildObjectModel(
			*objectType,
			*objectInputSize,
			*objectScoreThreshold,
			*objectIoUThreshold,
			*objectLabels,
			*objectClasses,
		)
		opts := append([]Option{WithModelPath(*objectModel)}, sharedOpts...)
		detectors = append(detectors, NewDetector(objModel, opts...))
	}

	return imagor.WithDetectors(detectors...)
}

func buildObjectModel(
	rawType string,
	inputSize int,
	scoreThreshold float64,
	iouThreshold float64,
	labelsFile string,
	classes string,
) Model {
	newRTDETR := func() *RTDETRModel {
		opts := []RTDETROption{
			WithRTDETRScoreThreshold(scoreThreshold),
		}
		if inputSize > 0 {
			opts = append(opts, WithRTDETRInputSize(inputSize))
		}
		if labelsFile != "" {
			opts = append(opts, WithRTDETRLabelsFile(labelsFile))
		}
		if classes != "" {
			opts = append(opts, WithRTDETRClasses(classes))
		}
		return NewRTDETRModel(opts...)
	}

	newYOLO := func(t YOLOType) *YOLOModel {
		opts := []YOLOOption{
			WithYOLOType(t),
			WithYOLOScoreThreshold(scoreThreshold),
			WithYOLOIoUThreshold(iouThreshold),
		}
		if inputSize > 0 {
			opts = append(opts, WithYOLOInputSize(inputSize))
		}
		if labelsFile != "" {
			opts = append(opts, WithYOLOLabelsFile(labelsFile))
		}
		if classes != "" {
			opts = append(opts, WithYOLOClasses(classes))
		}
		return NewYOLOModel(opts...)
	}

	switch strings.ToLower(strings.TrimSpace(rawType)) {
	case "", "auto":
		return NewAutoObjectModel(newRTDETR(), newYOLO(YOLOAuto))
	case "rtdetr", "dfine":
		return newRTDETR()
	case "yolox":
		return newYOLO(YOLOX)
	case "yolov8", "yolov9", "yolo11", "yolo12":
		return newYOLO(YOLOv8)
	case "yolov5":
		return newYOLO(YOLOv5)
	case "yolov10":
		return newYOLO(YOLOv10)
	default:
		return &invalidObjectModel{err: newInvalidObjectTypeError(rawType)}
	}
}

type invalidObjectModel struct {
	err error
}

func (m *invalidObjectModel) Configure(SessionInfo) error {
	return m.err
}

func (m *invalidObjectModel) OutputNames() []string {
	return nil
}

func (m *invalidObjectModel) Prepare([]byte, int, int, int) ([]ort.Tensor, PreprocessMeta, error) {
	return nil, PreprocessMeta{}, m.err
}

func (m *invalidObjectModel) Decode([]ort.Tensor, PreprocessMeta) ([]imagor.DetectorRegion, error) {
	return nil, m.err
}

func newInvalidObjectTypeError(raw string) error {
	return fmt.Errorf(
		"imagorvision: unsupported -vision-object-type %q (supported: %s)",
		raw,
		strings.Join(supportedObjectTypes, ", "),
	)
}
