package imagoronnx

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/cshum/imagor"
	"github.com/cshum/imagoronnx/ort"
)

//go:embed models/face_detection_yunet_2023mar.onnx
var defaultYuNetModel []byte

var (
	yunetStrides     = [3]int{8, 16, 32}
	yunetOutputNames = []string{
		"cls_8", "cls_16", "cls_32",
		"obj_8", "obj_16", "obj_32",
		"bbox_8", "bbox_16", "bbox_32",
	}
)

// YuNetOption configures a YuNetModel.
type YuNetOption func(*YuNetModel)

// WithYuNetScoreThreshold sets the minimum face confidence score (default 0.6).
func WithYuNetScoreThreshold(threshold float64) YuNetOption {
	return func(m *YuNetModel) {
		if threshold > 0 {
			m.scoreThreshold = threshold
		}
	}
}

// WithYuNetIoUThreshold sets the NMS IoU threshold (default 0.3).
func WithYuNetIoUThreshold(threshold float64) YuNetOption {
	return func(m *YuNetModel) {
		if threshold >= 0 {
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

func (m *YuNetModel) configureSession(sess *ort.Session) error {
	shapes := sess.InputShapes()
	if len(shapes) > 0 && len(shapes[0]) == 4 {
		h, w := shapes[0][2], shapes[0][3]
		if h > 0 && w > 0 {
			m.fixedHeight = int(h)
			m.fixedWidth = int(w)
		}
	}
	return nil
}

// OutputNames returns the YuNet classification, objectness, and bounding-box head names.
func (m *YuNetModel) OutputNames() []string {
	out := make([]string, len(yunetOutputNames))
	copy(out, yunetOutputNames)
	return out
}

// Prepare converts sRGB(A) pixels into YuNet's [1, 3, padH, padW] BGR float32
// tensor in [0, 255] with top-left placement and zero-padding on right/bottom.
func (m *YuNetModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if width <= 0 || height <= 0 || bands < 3 {
		return nil, PreprocessMeta{}, fmt.Errorf("yunet: invalid image dimensions %dx%dx%d", width, height, bands)
	}
	if len(pixels) < width*height*bands {
		return nil, PreprocessMeta{}, fmt.Errorf("yunet: pixel buffer too short (%d < %d)", len(pixels), width*height*bands)
	}

	scaledW, scaledH := width, height
	var canvasW, canvasH int

	if m.fixedWidth > 0 && m.fixedHeight > 0 {
		maxW, maxH := m.fixedWidth, m.fixedHeight
		if m.maxInputSize > 0 {
			maxW = min(maxW, m.maxInputSize)
			maxH = min(maxH, m.maxInputSize)
		}
		if width > maxW || height > maxH {
			scale := math.Min(float64(maxW)/float64(width), float64(maxH)/float64(height))
			scaledW = max(1, min(maxW, int(math.Round(float64(width)*scale))))
			scaledH = max(1, min(maxH, int(math.Round(float64(height)*scale))))
		}
		canvasW, canvasH = m.fixedWidth, m.fixedHeight
	} else {
		if m.maxInputSize > 0 && (width > m.maxInputSize || height > m.maxInputSize) {
			scale := float64(m.maxInputSize) / float64(max(width, height))
			scaledW = max(1, int(math.Round(float64(width)*scale)))
			scaledH = max(1, int(math.Round(float64(height)*scale)))
		}
		canvasW = ((scaledW-1)/32 + 1) * 32
		canvasH = ((scaledH-1)/32 + 1) * 32
	}

	src := pixels
	srcBands := bands
	if scaledW != width || scaledH != height {
		src = resizeBilinearRGB(pixels, width, height, bands, scaledW, scaledH)
		srcBands = 3
	}

	data := pixelsToNCHW(src, scaledW, scaledH, srcBands, canvasW, canvasH, true, 1.0)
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
	scaleX := meta.ScaleX
	scaleY := meta.ScaleY
	if scaleX <= 0 {
		scaleX = 1
	}
	if scaleY <= 0 {
		scaleY = 1
	}

	byName := make(map[string]ort.Tensor, len(outputs))
	for _, t := range outputs {
		byName[t.Name] = t
	}

	var candidates []imagor.DetectorRegion
	for _, stride := range yunetStrides {
		clsName := fmt.Sprintf("cls_%d", stride)
		objName := fmt.Sprintf("obj_%d", stride)
		bboxName := fmt.Sprintf("bbox_%d", stride)

		cls, okCls := byName[clsName]
		obj, okObj := byName[objName]
		bbox, okBbox := byName[bboxName]
		if !okCls || !okObj || !okBbox {
			return nil, fmt.Errorf("yunet: missing output tensors for stride %d", stride)
		}

		cols := meta.InputWidth / stride
		rows := meta.InputHeight / stride
		cells := rows * cols
		if len(cls.Float32) < cells || len(obj.Float32) < cells || len(bbox.Float32) < cells*4 {
			return nil, fmt.Errorf("yunet: output tensor size mismatch for stride %d (expected %d cells)", stride, cells)
		}

		fStride := float64(stride)
		srcW := float64(meta.SrcWidth)
		srcH := float64(meta.SrcHeight)

		for r := range rows {
			for c := range cols {
				idx := r*cols + c
				clsScore := clamp01(float64(cls.Float32[idx]))
				objScore := clamp01(float64(obj.Float32[idx]))
				score := math.Sqrt(clsScore * objScore)
				if math.IsNaN(score) || score < m.scoreThreshold {
					continue
				}

				bOff := idx * 4
				dx := float64(bbox.Float32[bOff])
				dy := float64(bbox.Float32[bOff+1])
				dw := float64(bbox.Float32[bOff+2])
				dh := float64(bbox.Float32[bOff+3])

				cx := (float64(c) + dx) * fStride
				cy := (float64(r) + dy) * fStride
				bw := math.Exp(dw) * fStride
				bh := math.Exp(dh) * fStride

				x1 := (cx - bw/2 - meta.PadLeft) / scaleX
				y1 := (cy - bh/2 - meta.PadTop) / scaleY
				x2 := (cx + bw/2 - meta.PadLeft) / scaleX
				y2 := (cy + bh/2 - meta.PadTop) / scaleY

				left := x1 / srcW
				top := y1 / srcH
				right := x2 / srcW
				bottom := y2 / srcH

				if !isFinite(left) || !isFinite(top) || !isFinite(right) || !isFinite(bottom) {
					continue
				}
				left = clamp01(left)
				top = clamp01(top)
				right = clamp01(right)
				bottom = clamp01(bottom)
				if right <= left || bottom <= top {
					continue
				}

				candidates = append(candidates, imagor.DetectorRegion{
					Left:   left,
					Top:    top,
					Right:  right,
					Bottom: bottom,
					Score:  math.Round(score*10000) / 10000,
					Name:   "face",
				})
			}
		}
	}

	return nms(candidates, m.iouThreshold), nil
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
