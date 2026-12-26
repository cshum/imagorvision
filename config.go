// Package imagorvision adds ONNX Runtime face detection, object detection, and
// metadata annotations (image embeddings and classification) to imagor.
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

// WithVision is a config.Option that registers ONNX detector and metadata
// annotator flags and wires enabled components into any imagor.DetectorAdder
// and imagor.MetadataAnnotatorAdder processor (such as vipsprocessor.Processor).
//
// It must be listed after vipsconfig.WithVips in config.CreateServer so the
// processor already exists in app.Processors when this option runs.
func WithVision(fs *flag.FlagSet, cb func() (*zap.Logger, bool)) imagor.Option {
	disableFaceDetector := fs.Bool("vision-disable-face-detector", false,
		"disable ONNX YuNet face detection")
	faceModel := fs.String("vision-face-model", "",
		"optional path to a custom YuNet ONNX model file (defaults to embedded YuNet unless face detection is disabled)")
	faceScoreThreshold := fs.Float64("vision-face-score-threshold", 0.6,
		"minimum face detection confidence score in [0, 1]")
	faceIoUThreshold := fs.Float64("vision-face-iou-threshold", 0.3,
		"intersection-over-union threshold for face NMS in [0, 1]")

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

	preprocessNames := strings.Join(preprocessPresetNames(), ", ")
	embedModel := fs.String("vision-embed-model", "",
		"path to a single-input ONNX image embedding model (enables filters:embed() on /meta)")
	embedInputSize := fs.Int("vision-embed-input-size", 0,
		"square input size in pixels for the embedding model (0 auto-detects from model or defaults to 224)")
	embedPreprocess := fs.String("vision-embed-preprocess", "clip",
		fmt.Sprintf("image preprocessing preset for embedding (%s)", preprocessNames))
	embedOutput := fs.String("vision-embed-output", "",
		"optional ONNX output tensor name for embedding (auto-selected when empty)")
	embedDisableNormalize := fs.Bool("vision-embed-disable-normalize", false,
		"disable L2 unit normalization on embedding vectors")

	classifyModel := fs.String("vision-classify-model", "",
		"path to a single-input ONNX image classification model (enables filters:classify() on /meta)")
	classifyLabels := fs.String("vision-classify-labels", "",
		"optional path to a newline-delimited class labels file for classification")
	classifyInputSize := fs.Int("vision-classify-input-size", 0,
		"square input size in pixels for the classification model (0 auto-detects from model or defaults to 224)")
	classifyPreprocess := fs.String("vision-classify-preprocess", "imagenet",
		fmt.Sprintf("image preprocessing preset for classification (%s)", preprocessNames))
	classifyOutput := fs.String("vision-classify-output", "",
		"optional ONNX output tensor name for classification (auto-selected when empty)")
	classifyActivation := fs.String("vision-classify-activation", "softmax",
		fmt.Sprintf("score activation for classification outputs (%s)", strings.Join(classifyActivationNames[:], ", ")))
	classifyTopK := fs.Int("vision-classify-top-k", defaultClassifyTopK,
		"default number of top classification predictions to return")
	classifyScoreThreshold := fs.Float64("vision-classify-score-threshold", 0,
		"minimum classification prediction score in [0, 1] (0 disables threshold filtering)")

	threads := fs.Int("vision-threads", 1,
		"ONNX Runtime intra-op thread count per session")
	cacheSize := fs.Int("vision-cache-size", 0,
		"result cache size in entries per detector or annotator (0 disables caching)")
	cacheTTL := fs.Duration("vision-cache-ttl", 0,
		"result cache TTL (0 means no expiry)")

	logger, isDebug := cb()

	sharedOpts := []Option{
		WithLogger(logger),
		WithDebug(isDebug),
		WithThreads(*threads),
		WithCacheSize(*cacheSize),
		WithCacheTTL(*cacheTTL),
	}

	var detectors []imagor.Detector
	if !*disableFaceDetector {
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

	var annotators []imagor.MetadataAnnotator
	if *embedModel != "" {
		preset, err := parsePreprocessPreset("-vision-embed-preprocess", *embedPreprocess, PreprocessCLIP)
		embedOpts := []EmbedOption{
			WithEmbedPreprocess(preset),
			WithEmbedNormalize(!*embedDisableNormalize),
		}
		if *embedInputSize > 0 {
			embedOpts = append(embedOpts, WithEmbedInputSize(*embedInputSize))
		}
		if *embedOutput != "" {
			embedOpts = append(embedOpts, WithEmbedOutputName(*embedOutput))
		}
		opts := append([]Option{WithModelPath(*embedModel)}, sharedOpts...)
		if err != nil {
			opts = append(opts, withInitError(err))
		}
		annotators = append(annotators, NewAnnotator("embed", NewEmbedModel(embedOpts...), opts...))
	}

	if *classifyModel != "" {
		preset, presetErr := parsePreprocessPreset("-vision-classify-preprocess", *classifyPreprocess, PreprocessImageNet)
		act, actErr := parseClassifyActivation(*classifyActivation)
		classifyOpts := []ClassifyOption{
			WithClassifyPreprocess(preset),
			WithClassifyActivation(act),
			WithClassifyTopK(*classifyTopK),
		}
		if *classifyScoreThreshold > 0 {
			classifyOpts = append(classifyOpts, WithClassifyScoreThreshold(*classifyScoreThreshold))
		}
		if *classifyInputSize > 0 {
			classifyOpts = append(classifyOpts, WithClassifyInputSize(*classifyInputSize))
		}
		if *classifyLabels != "" {
			classifyOpts = append(classifyOpts, WithClassifyLabelsFile(*classifyLabels))
		}
		if *classifyOutput != "" {
			classifyOpts = append(classifyOpts, WithClassifyOutputName(*classifyOutput))
		}
		opts := append([]Option{WithModelPath(*classifyModel)}, sharedOpts...)
		if presetErr != nil {
			opts = append(opts, withInitError(presetErr))
		}
		if actErr != nil {
			opts = append(opts, withInitError(actErr))
		}
		annotators = append(annotators, NewAnnotator("classify", NewClassifyModel(classifyOpts...), opts...))
	}

	detOpt := imagor.WithDetectors(detectors...)
	annOpt := imagor.WithMetadataAnnotators(annotators...)
	return func(app *imagor.Imagor) {
		detOpt(app)
		annOpt(app)
	}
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
		return ObjectAuto, fmt.Errorf(
			"imagorvision: unsupported -vision-object-type %q (supported: %s)",
			raw,
			strings.Join(supportedObjectTypes, ", "),
		)
	}
}

func parsePreprocessPreset(flagName, raw string, fallback PreprocessPreset) (PreprocessPreset, error) {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "" {
		return fallback, nil
	}
	for i, spec := range preprocessSpecs {
		if spec.name == trimmed {
			return PreprocessPreset(i), nil
		}
	}
	return fallback, fmt.Errorf(
		"imagorvision: unsupported %s %q (supported: %s)",
		flagName,
		raw,
		strings.Join(preprocessPresetNames(), ", "),
	)
}

func parseClassifyActivation(raw string) (ClassifyActivation, error) {
	trimmed := strings.ToLower(strings.TrimSpace(raw))
	if trimmed == "" {
		return ActivationSoftmax, nil
	}
	for i, name := range classifyActivationNames {
		if name == trimmed {
			return ClassifyActivation(i), nil
		}
	}
	return ActivationSoftmax, fmt.Errorf(
		"imagorvision: unsupported -vision-classify-activation %q (supported: %s)",
		raw,
		strings.Join(classifyActivationNames[:], ", "),
	)
}
