package imagorvision

import (
	"errors"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

// AutoObjectModel implements Model and ModelConfigurator by inspecting the
// ONNX model's output tensors during Startup and delegating to either
// RTDETRModel (for RT-DETR / D-FINE models) or YOLOModel (for YOLOX,
// YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, and YOLOv10 models).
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

// Configure selects RTDETRModel when the session exposes RT-DETR / D-FINE
// outputs (labels/boxes/scores or logits/pred_boxes), and YOLOModel otherwise.
func (m *AutoObjectModel) Configure(info SessionInfo) error {
	m.active = nil
	if _, ok := detectRTDETRSchema(info.OutputNames); ok {
		if m.rtdetr == nil {
			m.rtdetr = NewRTDETRModel()
		}
		if err := m.rtdetr.Configure(info); err != nil {
			return err
		}
		m.active = m.rtdetr
		return nil
	}
	if m.yolo == nil {
		m.yolo = NewYOLOModel()
	}
	if err := m.yolo.Configure(info); err != nil {
		return err
	}
	m.active = m.yolo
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
		return nil, PreprocessMeta{}, errors.New("imagorvision: auto object model not configured")
	}
	return m.active.Prepare(pixels, width, height, bands)
}

// Decode delegates output decoding to the selected model.
func (m *AutoObjectModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if m.active == nil {
		return nil, errors.New("imagorvision: auto object model not configured")
	}
	return m.active.Decode(outputs, meta)
}
