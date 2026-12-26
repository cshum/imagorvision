package imagorvision

import (
	"fmt"
	"math"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

// ObjectType selects the object detection model architecture.
type ObjectType int

const (
	// ObjectAuto infers the object detection architecture from the ONNX model's
	// output tensors during Startup.
	ObjectAuto ObjectType = iota
	// ObjectRTDETR handles RT-DETR and D-FINE models (postprocessed
	// labels/boxes/scores or logits/pred_boxes).
	ObjectRTDETR
	// ObjectYOLOX handles Megvii YOLOX grid-encoded outputs ([1, N, 5+C]).
	ObjectYOLOX
	// ObjectYOLOv8 handles YOLOv8, YOLOv9, YOLO11, and YOLO12 anchor-free
	// outputs ([1, 4+C, N] or transposed [1, N, 4+C]).
	ObjectYOLOv8
	// ObjectYOLOv5 handles YOLOv5 multi-anchor outputs ([1, N, 5+C]).
	ObjectYOLOv5
	// ObjectYOLOv10 handles YOLOv10 end-to-end NMS-free outputs ([1, N, 6]).
	ObjectYOLOv10
)

const (
	defaultRTDETRScoreThreshold = 0.5
	defaultYOLOScoreThreshold   = 0.25
	defaultYOLOIoUThreshold     = 0.45
)

// String returns the canonical lowercase name of the object model type.
func (t ObjectType) String() string {
	switch t {
	case ObjectAuto:
		return "auto"
	case ObjectRTDETR:
		return "rtdetr"
	case ObjectYOLOX:
		return "yolox"
	case ObjectYOLOv8:
		return "yolov8"
	case ObjectYOLOv5:
		return "yolov5"
	case ObjectYOLOv10:
		return "yolov10"
	default:
		return fmt.Sprintf("object(%d)", int(t))
	}
}

// ObjectOption configures an ObjectModel.
type ObjectOption func(*ObjectModel)

// WithObjectType sets the object detection architecture (default ObjectAuto).
func WithObjectType(t ObjectType) ObjectOption {
	return func(m *ObjectModel) {
		if t >= ObjectAuto && t <= ObjectYOLOv10 {
			m.objectType = t
		}
	}
}

// WithObjectInputSize sets the square input dimension for the object model.
// Passing 0 auto-detects static model shapes during Startup or defaults to 640.
func WithObjectInputSize(size int) ObjectOption {
	return func(m *ObjectModel) {
		m.setInputSize(size)
	}
}

// WithObjectScoreThreshold sets the minimum confidence score in [0, 1].
// When unset, ObjectModel defaults to 0.5 for RT-DETR/D-FINE and 0.25 for YOLO.
func WithObjectScoreThreshold(threshold float64) ObjectOption {
	return func(m *ObjectModel) {
		m.setScoreThreshold(threshold)
	}
}

// WithObjectIoUThreshold sets the YOLO NMS IoU threshold in [0, 1] (default 0.45).
func WithObjectIoUThreshold(threshold float64) ObjectOption {
	return func(m *ObjectModel) {
		if !math.IsNaN(threshold) && threshold >= 0 && threshold <= 1 {
			m.iouThreshold = threshold
		}
	}
}

// WithObjectLabels sets a custom class label table indexed by class ID.
func WithObjectLabels(labels []string) ObjectOption {
	return func(m *ObjectModel) {
		m.setLabels(labels)
	}
}

// WithObjectLabelsFile loads newline-delimited class labels from path during Startup.
func WithObjectLabelsFile(path string) ObjectOption {
	return func(m *ObjectModel) {
		m.labelsFile = path
	}
}

// WithObjectClasses restricts detections to the given class names (case-insensitive).
// Passing no non-empty names disables class filtering.
func WithObjectClasses(classes ...string) ObjectOption {
	return func(m *ObjectModel) {
		m.classes = normalizeClassSet(classes)
	}
}

// WithObjectIncludeOrigSizes controls whether RT-DETR postprocessed mode emits
// the "orig_target_sizes" input tensor (auto-detected during Configure when unset).
func WithObjectIncludeOrigSizes(include bool) ObjectOption {
	return func(m *ObjectModel) {
		v := include
		m.includeOrigSizes = &v
	}
}

// ObjectModel implements Model and ModelConfigurator for ONNX object detection
// models: RT-DETR, D-FINE, YOLOX, YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, and YOLOv10.
type ObjectModel struct {
	objectConfig
	objectType       ObjectType
	resolvedType     ObjectType
	iouThreshold     float64
	includeOrigSizes *bool
	outputName       string
	rtdetrSchema     rtdetrSchema
}

// NewObjectModel constructs an ObjectModel with COCO-80 labels, 640x640 default
// input, automatic architecture detection, and model-appropriate default
// thresholds (0.5 for RT-DETR/D-FINE, 0.25 score / 0.45 IoU for YOLO).
func NewObjectModel(opts ...ObjectOption) *ObjectModel {
	m := &ObjectModel{
		objectConfig: newObjectConfig(),
		objectType:   ObjectAuto,
		resolvedType: ObjectAuto,
		iouThreshold: defaultYOLOIoUThreshold,
		outputName:   "output0",
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	m.resolvedType = m.objectType
	return m
}

func (m *ObjectModel) effectiveScoreThreshold() float64 {
	if m.scoreThresholdSet {
		return m.scoreThreshold
	}
	if m.resolvedType == ObjectRTDETR {
		return defaultRTDETRScoreThreshold
	}
	return defaultYOLOScoreThreshold
}

func (m *ObjectModel) effectiveOutputName() string {
	if m.outputName != "" {
		return m.outputName
	}
	return "output0"
}

// Configure loads optional label files, validates or adopts static input shapes,
// detects the architecture when ObjectAuto is selected, and binds input/output
// tensor names.
func (m *ObjectModel) Configure(info SessionInfo) error {
	if m.labels == nil && m.labelsFile == "" {
		m.labels = slices.Clone(cocoLabels)
	}
	if err := m.loadLabels(); err != nil {
		return err
	}

	m.resolvedType = m.objectType
	if m.objectType == ObjectRTDETR || (m.objectType == ObjectAuto && hasRTDETROutputs(info.OutputNames)) {
		if err := m.configureRTDETR(info); err != nil {
			m.resolvedType = m.objectType
			return err
		}
		m.resolvedType = ObjectRTDETR
		return nil
	}

	if err := m.configureYOLO(info); err != nil {
		m.resolvedType = m.objectType
		return err
	}
	return nil
}

// OutputNames returns the ONNX output tensor names for the active object architecture.
func (m *ObjectModel) OutputNames() []string {
	if m.resolvedType == ObjectRTDETR {
		return m.rtdetrOutputNames()
	}
	return []string{m.effectiveOutputName()}
}

// Prepare converts row-major sRGB(A) pixels into model input tensors for the
// active object detection architecture.
func (m *ObjectModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if m.resolvedType == ObjectRTDETR {
		return m.prepareRTDETR(pixels, width, height, bands)
	}
	return m.prepareYOLO(pixels, width, height, bands)
}

// Decode converts raw ONNX output tensors into normalized DetectorRegions for
// the active object detection architecture.
func (m *ObjectModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if m.resolvedType == ObjectRTDETR {
		return m.decodeRTDETR(outputs, meta)
	}
	return m.decodeYOLO(outputs, meta)
}
