package imagoronnx

import (
	"errors"
	"fmt"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagoronnx/ort"
)

// AutoObjectModel implements Model and ModelConfigurator by inspecting the
// ONNX model's output tensors during Startup and delegating to either
// RTDETRModel (for RT-DETR / D-FINE models) or YOLOModel (for YOLOX,
// YOLOv8/YOLOv9/YOLO11, YOLOv5, and YOLOv10 models).
type AutoObjectModel struct {
	rtdetr *RTDETRModel
	yolo   *YOLOModel
	active Model
}

// NewAutoObjectModel creates an AutoObjectModel backed by rtdetr and yolo.
// Nil arguments fall back to NewRTDETRModel() and NewYOLOModel() respectively.
func NewAutoObjectModel(rtdetr *RTDETRModel, yolo *YOLOModel) *AutoObjectModel {
	if rtdetr == nil {
		rtdetr = NewRTDETRModel()
	}
	if yolo == nil {
		yolo = NewYOLOModel()
	}
	return &AutoObjectModel{
		rtdetr: rtdetr,
		yolo:   yolo,
	}
}

func isRTDETROutputs(outputNames []string) bool {
	if slices.Contains(outputNames, "labels") &&
		slices.Contains(outputNames, "boxes") &&
		slices.Contains(outputNames, "scores") {
		return true
	}
	return slices.Contains(outputNames, "logits") &&
		slices.Contains(outputNames, "pred_boxes")
}

// Configure selects RTDETRModel when the session exposes RT-DETR / D-FINE
// outputs (labels/boxes/scores or logits/pred_boxes), and YOLOModel otherwise.
func (m *AutoObjectModel) Configure(info SessionInfo) error {
	if isRTDETROutputs(info.OutputNames) {
		m.active = m.rtdetr
	} else {
		m.active = m.yolo
	}
	if cfg, ok := m.active.(ModelConfigurator); ok {
		return cfg.Configure(info)
	}
	return nil
}

// OutputNames returns the active model's ONNX output tensor names.
func (m *AutoObjectModel) OutputNames() []string {
	if m.active == nil {
		return nil
	}
	return m.active.OutputNames()
}

// Prepare delegates input tensor preparation to the selected model.
func (m *AutoObjectModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if m.active == nil {
		return nil, PreprocessMeta{}, errors.New("imagoronnx: auto object model not configured")
	}
	return m.active.Prepare(pixels, width, height, bands)
}

// Decode delegates output decoding to the selected model.
func (m *AutoObjectModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if m.active == nil {
		return nil, errors.New("imagoronnx: auto object model not configured")
	}
	return m.active.Decode(outputs, meta)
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
		"imagoronnx: unsupported --onnx-object-type %q (supported: auto, rtdetr, dfine, yolox, yolov8, yolov9, yolo11, yolov5, yolov10)",
		raw,
	)
}
