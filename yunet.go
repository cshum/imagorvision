package imagorvision

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

//go:embed models/face_detection_yunet_2023mar.onnx
var defaultYuNetModel []byte

// DefaultYuNetModelBytes returns a copy of the embedded YuNet ONNX model bytes.
func DefaultYuNetModelBytes() []byte {
	return slices.Clone(defaultYuNetModel)
}

var (
	yunetHeads = [3]struct {
		stride int
		cls    string
		obj    string
		bbox   string
	}{
		{stride: 8, cls: "cls_8", obj: "obj_8", bbox: "bbox_8"},
		{stride: 16, cls: "cls_16", obj: "obj_16", bbox: "bbox_16"},
		{stride: 32, cls: "cls_32", obj: "obj_32", bbox: "bbox_32"},
	}
	yunetOutputNames = []string{
		"cls_8", "cls_16", "cls_32",
		"obj_8", "obj_16", "obj_32",
		"bbox_8", "bbox_16", "bbox_32",
	}
)

// YuNetOption configures a YuNetModel.
type YuNetOption func(*YuNetModel)

// WithYuNetScoreThreshold sets the minimum face confidence score in [0, 1] (default 0.6).
func WithYuNetScoreThreshold(threshold float64) YuNetOption {
	return func(m *YuNetModel) {
		if !math.IsNaN(threshold) && threshold >= 0 && threshold <= 1 {
			m.scoreThreshold = threshold
		}
	}
}

// WithYuNetIoUThreshold sets the NMS IoU threshold in [0, 1] (default 0.3).
func WithYuNetIoUThreshold(threshold float64) YuNetOption {
	return func(m *YuNetModel) {
		if !math.IsNaN(threshold) && threshold >= 0 && threshold <= 1 {
			m.iouThreshold = threshold
		}
	}
}

// WithYuNetMaxInputSize caps the longest input dimension before padding.
// Larger images are downscaled preserving aspect ratio. 0 disables capping.
func WithYuNetMaxInputSize(size int) YuNetOption {
	return func(m *YuNetModel) {
		if size >= 0 {
			m.maxInputSize = size
		}
	}
}

// YuNetModel implements Model for OpenCV Zoo's YuNet face detector
// (face_detection_yunet_2023mar.onnx).
type YuNetModel struct {
	scoreThreshold float64
	iouThreshold   float64
	maxInputSize   int
	fixedWidth     int
	fixedHeight    int
}

// NewYuNetModel constructs a YuNetModel with default thresholds matching OpenCV FaceDetectorYN.
func NewYuNetModel(opts ...YuNetOption) *YuNetModel {
	m := &YuNetModel{
		scoreThreshold: 0.6,
		iouThreshold:   0.3,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	return m
}

func (*YuNetModel) defaultModelBytes() []byte {
	return defaultYuNetModel
}

// Configure adapts YuNetModel to static input shapes declared by the ONNX model.
func (m *YuNetModel) Configure(info SessionInfo) error {
	if len(info.InputShapes) > 0 && len(info.InputShapes[0]) == 4 {
		h, w := info.InputShapes[0][2], info.InputShapes[0][3]
		if h > 0 && w > 0 {
			if h > int64(math.MaxInt) || w > int64(math.MaxInt) {
				return fmt.Errorf("yunet: static input shape %dx%d overflows int", w, h)
			}
			if _, ok := tensorBufferLen(int(w), int(h)); !ok {
				return fmt.Errorf("yunet: static input shape %dx%d exceeds tensor allocation limits", w, h)
			}
			m.fixedHeight = int(h)
			m.fixedWidth = int(w)
		}
	}
	return nil
}

// OutputNames returns the YuNet classification, objectness, and bounding-box head names.
func (m *YuNetModel) OutputNames() []string {
	return slices.Clone(yunetOutputNames)
}

// Prepare converts sRGB(A) pixels into YuNet's [1, 3, padH, padW] BGR float32
// tensor in [0, 255] with top-left placement and zero-padding on right/bottom.
func (m *YuNetModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if err := validatePixels("yunet", pixels, width, height, bands); err != nil {
		return nil, PreprocessMeta{}, err
	}

	maxW, maxH := m.maxInputSize, m.maxInputSize
	if m.fixedWidth > 0 && m.fixedHeight > 0 {
		if maxW <= 0 || m.fixedWidth < maxW {
			maxW = m.fixedWidth
		}
		if maxH <= 0 || m.fixedHeight < maxH {
			maxH = m.fixedHeight
		}
	}

	scaledW, scaledH := width, height
	if maxW > 0 && maxH > 0 && (width > maxW || height > maxH) {
		scale := math.Min(float64(maxW)/float64(width), float64(maxH)/float64(height))
		scaledW = max(1, min(maxW, int(math.Round(float64(width)*scale))))
		scaledH = max(1, min(maxH, int(math.Round(float64(height)*scale))))
	}

	canvasW, canvasH := m.fixedWidth, m.fixedHeight
	if canvasW <= 0 || canvasH <= 0 {
		if scaledW > math.MaxInt-31 || scaledH > math.MaxInt-31 {
			return nil, PreprocessMeta{}, fmt.Errorf("yunet: input dimensions %dx%d overflow padded canvas", scaledW, scaledH)
		}
		canvasW = ((scaledW-1)/32 + 1) * 32
		canvasH = ((scaledH-1)/32 + 1) * 32
	}

	total, ok := tensorBufferLen(canvasW, canvasH)
	if !ok {
		return nil, PreprocessMeta{}, fmt.Errorf("yunet: input tensor dimensions %dx%d exceed allocation limits", canvasW, canvasH)
	}

	data := make([]float32, total)
	writeResizedNCHW(data, canvasW, canvasH, 0, 0, scaledW, scaledH, pixels, width, height, bands, true, 1.0)
	meta := PreprocessMeta{
		SrcWidth:    width,
		SrcHeight:   height,
		InputWidth:  canvasW,
		InputHeight: canvasH,
		ScaleX:      float64(scaledW) / float64(width),
		ScaleY:      float64(scaledH) / float64(height),
	}
	tensor := ort.Tensor{
		Name:    "input",
		Shape:   []int64{1, 3, int64(canvasH), int64(canvasW)},
		Float32: data,
	}
	return []ort.Tensor{tensor}, meta, nil
}

// Decode decodes YuNet's multi-stride (8, 16, 32) heads into normalized
// DetectorRegions with label "face" and applies NMS.
func (m *YuNetModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 || meta.InputWidth <= 0 || meta.InputHeight <= 0 {
		return nil, errors.New("yunet: invalid preprocess metadata dimensions")
	}

	unmap := newBoxUnmapper(meta)
	threshSq := m.scoreThreshold * m.scoreThreshold

	var candidates []imagor.DetectorRegion
	for _, head := range yunetHeads {
		cls, okCls := findTensor(outputs, head.cls)
		obj, okObj := findTensor(outputs, head.obj)
		bbox, okBbox := findTensor(outputs, head.bbox)
		if !okCls || !okObj || !okBbox {
			return nil, fmt.Errorf("yunet: missing output tensors for stride %d", head.stride)
		}

		cols := meta.InputWidth / head.stride
		rows := meta.InputHeight / head.stride
		cells := rows * cols
		if len(cls.Float32) < cells || len(obj.Float32) < cells || len(bbox.Float32) < cells*4 {
			return nil, fmt.Errorf("yunet: output tensor size mismatch for stride %d (expected %d cells)", head.stride, cells)
		}

		fStride := float64(head.stride)
		for r := range rows {
			for c := range cols {
				idx := r*cols + c
				rawCls := float64(cls.Float32[idx])
				rawObj := float64(obj.Float32[idx])
				if !isFinite(rawCls) || !isFinite(rawObj) {
					continue
				}
				prod := clamp01(rawCls) * clamp01(rawObj)
				if prod < threshSq {
					continue
				}
				score := math.Sqrt(prod)
				if score < m.scoreThreshold {
					continue
				}

				bOff := idx * 4
				cx := (float64(c) + float64(bbox.Float32[bOff])) * fStride
				cy := (float64(r) + float64(bbox.Float32[bOff+1])) * fStride
				bw := math.Exp(float64(bbox.Float32[bOff+2])) * fStride
				bh := math.Exp(float64(bbox.Float32[bOff+3])) * fStride

				if region, ok := unmap.cxcywh(cx, cy, bw, bh, score, "face"); ok {
					candidates = append(candidates, region)
				}
			}
		}
	}

	return nms(candidates, m.iouThreshold), nil
}
