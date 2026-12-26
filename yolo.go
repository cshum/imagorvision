package imagorvision

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

// YOLOType selects the YOLO preprocessing and postprocessing variant.
type YOLOType int

const (
	// YOLOAuto infers the YOLO variant from the model's output tensor shape at Startup.
	YOLOAuto YOLOType = iota
	// YOLOv8 handles YOLOv8, YOLOv9, YOLO11, and YOLO12 anchor-free outputs
	// ([1, 4+C, N] or transposed [1, N, 4+C]).
	YOLOv8
	// YOLOX handles Megvii YOLOX grid-encoded outputs ([1, N, 5+C]).
	YOLOX
	// YOLOv5 handles YOLOv5 multi-anchor outputs ([1, N, 5+C]).
	YOLOv5
	// YOLOv10 handles YOLOv10 end-to-end NMS-free outputs ([1, N, 6]).
	YOLOv10
)

var (
	yoloxStrides3  = []int{8, 16, 32}
	yoloxStrides4  = []int{8, 16, 32, 64}
	yoloxLetterbox = letterboxSpec{padVal: 114, centered: false, bgr: true, scale: 1.0}
	yoloLetterbox  = letterboxSpec{padVal: 114, centered: true, bgr: false, scale: 1.0 / 255.0}
)

// String returns the canonical lowercase name of the YOLO variant.
func (t YOLOType) String() string {
	switch t {
	case YOLOAuto:
		return "auto"
	case YOLOv8:
		return "yolov8"
	case YOLOX:
		return "yolox"
	case YOLOv5:
		return "yolov5"
	case YOLOv10:
		return "yolov10"
	default:
		return fmt.Sprintf("yolo(%d)", int(t))
	}
}

// YOLOOption configures a YOLOModel.
type YOLOOption func(*YOLOModel)

// WithYOLOType sets the YOLO variant (default YOLOAuto).
func WithYOLOType(t YOLOType) YOLOOption {
	return func(m *YOLOModel) {
		if t >= YOLOAuto && t <= YOLOv10 {
			m.yoloType = t
		}
	}
}

// WithYOLOInputSize sets the square input dimension for YOLO models.
// Passing 0 auto-detects static model shapes during Startup or defaults to 640.
func WithYOLOInputSize(size int) YOLOOption {
	return func(m *YOLOModel) {
		m.setInputSize(size)
	}
}

// WithYOLOScoreThreshold sets the minimum confidence score in [0, 1] (default 0.25).
func WithYOLOScoreThreshold(threshold float64) YOLOOption {
	return func(m *YOLOModel) {
		m.setScoreThreshold(threshold)
	}
}

// WithYOLOIoUThreshold sets the NMS IoU threshold in [0, 1] (default 0.45).
func WithYOLOIoUThreshold(threshold float64) YOLOOption {
	return func(m *YOLOModel) {
		if !math.IsNaN(threshold) && threshold >= 0 && threshold <= 1 {
			m.iouThreshold = threshold
		}
	}
}

// WithYOLOLabels sets a custom class label table indexed by class ID.
func WithYOLOLabels(labels []string) YOLOOption {
	return func(m *YOLOModel) {
		m.setLabels(labels)
	}
}

// WithYOLOLabelsFile loads newline-delimited class labels from path during Startup.
func WithYOLOLabelsFile(path string) YOLOOption {
	return func(m *YOLOModel) {
		m.labelsFile = path
	}
}

// WithYOLOClasses restricts detections to the given class names (case-insensitive).
// Passing no non-empty names disables class filtering.
func WithYOLOClasses(classes ...string) YOLOOption {
	return func(m *YOLOModel) {
		m.classes = normalizeClassSet(classes)
	}
}

// YOLOModel implements Model and ModelConfigurator for YOLOX,
// YOLOv8/YOLOv9/YOLO11/YOLO12, YOLOv5, and YOLOv10 ONNX object detectors.
type YOLOModel struct {
	objectConfig
	yoloType     YOLOType
	resolvedType YOLOType
	iouThreshold float64
	outputName   string
}

// NewYOLOModel constructs a YOLOModel with COCO-80 labels, 640x640 default input,
// 0.25 score threshold, 0.45 IoU threshold, and automatic variant detection.
func NewYOLOModel(opts ...YOLOOption) *YOLOModel {
	m := &YOLOModel{
		objectConfig: newObjectConfig(0.25),
		yoloType:     YOLOAuto,
		resolvedType: YOLOAuto,
		iouThreshold: 0.45,
		outputName:   "output0",
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	m.resolvedType = m.yoloType
	return m
}

// Configure validates/adopts static input shapes, loads optional label files,
// selects input/output tensor names, and resolves YOLOAuto from output shapes.
func (m *YOLOModel) Configure(info SessionInfo) error {
	if err := m.loadLabels(); err != nil {
		return err
	}

	if len(info.InputNames) > 0 && info.InputNames[0] != "" {
		m.inputName = info.InputNames[0]
	}
	if len(info.OutputNames) > 0 && info.OutputNames[0] != "" {
		m.outputName = info.OutputNames[0]
	}

	if err := m.configureInputSize("yolo", info); err != nil {
		return err
	}

	if m.yoloType != YOLOAuto {
		m.resolvedType = m.yoloType
		return nil
	}

	outIdx := slices.Index(info.OutputNames, m.outputName)
	if outIdx < 0 && len(info.OutputShapes) > 0 {
		outIdx = 0
	}
	if outIdx >= 0 && outIdx < len(info.OutputShapes) && len(info.OutputShapes[outIdx]) > 0 {
		detected, err := detectYOLOTypeFromShape(info.OutputShapes[outIdx], m.inputSize, len(m.labels))
		if err != nil {
			return err
		}
		m.resolvedType = detected
	}
	return nil
}

// OutputNames returns the ONNX output tensor name selected for this YOLO model.
func (m *YOLOModel) OutputNames() []string {
	name := m.outputName
	if name == "" {
		name = "output0"
	}
	return []string{name}
}

// Prepare letterboxes sRGB(A) pixels into the model's square NCHW input tensor.
// YOLOX uses top-left BGR [0, 255] padding with value 114; YOLOv5/v8/v10 use
// centered RGB [0, 1] padding with value 114/255.
func (m *YOLOModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if err := validatePixels("yolo", pixels, width, height, bands); err != nil {
		return nil, PreprocessMeta{}, err
	}

	size := m.effectiveInputSize()
	spec := yoloLetterbox
	if m.resolvedType == YOLOX {
		spec = yoloxLetterbox
	}
	data, meta := letterboxToNCHW(pixels, width, height, bands, size, size, spec)

	tensor := ort.Tensor{
		Name:    m.effectiveInputName(),
		Shape:   []int64{1, 3, int64(size), int64(size)},
		Float32: data,
	}
	return []ort.Tensor{tensor}, meta, nil
}

// Decode converts the YOLO output tensor into normalized DetectorRegions.
func (m *YOLOModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 {
		return nil, errors.New("yolo: invalid preprocess metadata dimensions")
	}

	outName := m.outputName
	if outName == "" {
		outName = "output0"
	}
	outT, ok := findTensor(outputs, outName)
	if !ok {
		if len(outputs) == 1 {
			outT = outputs[0]
		} else {
			return nil, fmt.Errorf("yolo: missing output tensor %q", outName)
		}
	}
	if outT.Float32 == nil {
		return nil, fmt.Errorf("yolo: output tensor %q must be float32", outT.Name)
	}

	d1, d2, err := extract2DShape("yolo", outT.Shape)
	if err != nil {
		return nil, err
	}
	if d1 > 0 && d2 > 0 {
		if d1 > math.MaxInt/d2 || len(outT.Float32) < d1*d2 {
			return nil, fmt.Errorf("yolo: output tensor length %d is smaller than %d*%d", len(outT.Float32), d1, d2)
		}
	}

	variant := m.resolvedType
	if variant == YOLOAuto {
		inputSize := meta.InputWidth
		if inputSize <= 0 {
			inputSize = m.inputSize
		}
		detected, err := detectYOLOTypeFromShape(outT.Shape, inputSize, len(m.labels))
		if err != nil {
			return nil, err
		}
		if detected == YOLOX {
			return nil, errors.New("yolo: runtime output shape matched YOLOX, but model was not configured as YOLOX before preprocessing; set WithYOLOType(YOLOX) or -vision-object-type yolox")
		}
		variant = detected
	}

	unmap := newBoxUnmapper(meta)
	switch variant {
	case YOLOX:
		return m.decodeYOLOX(outT.Float32, d1, d2, meta, unmap)
	case YOLOv8:
		return m.decodeYOLOv8(outT.Float32, d1, d2, unmap)
	case YOLOv5:
		return m.decodeYOLOv5(outT.Float32, d1, d2, unmap)
	case YOLOv10:
		return m.decodeYOLOv10(outT.Float32, d1, d2, unmap)
	default:
		return nil, fmt.Errorf("yolo: unsupported variant %s", variant)
	}
}

func (m *YOLOModel) decodeYOLOX(data []float32, n, attrs int, meta PreprocessMeta, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs < 6 {
		return nil, fmt.Errorf("yolo: yolox output requires at least 6 attributes per proposal, got %d", attrs)
	}
	inputW, inputH := meta.InputWidth, meta.InputHeight
	if inputW <= 0 || inputH <= 0 {
		inputW, inputH = m.inputSize, m.inputSize
	}

	g3 := gridCellCount(inputW, inputH, yoloxStrides3)
	g4 := gridCellCount(inputW, inputH, yoloxStrides4)
	var strides []int
	switch {
	case g3 > 0 && n == g3:
		strides = yoloxStrides3
	case g4 > 0 && n == g4:
		strides = yoloxStrides4
	default:
		return nil, fmt.Errorf("yolo: yolox proposal count %d does not match FPN grid (%d or %d) for input %dx%d", n, g3, g4, inputW, inputH)
	}

	var candidates []imagor.DetectorRegion
	idx := 0
	for _, stride := range strides {
		cols := inputW / stride
		rows := inputH / stride
		fStride := float64(stride)
		for r := range rows {
			for c := range cols {
				off := idx * attrs
				idx++

				row := data[off : off+attrs]
				bestClass, score, ok := scoreWithObjectness(row, m.scoreThreshold)
				if !ok {
					continue
				}
				name, ok := m.matchClass(bestClass)
				if !ok {
					continue
				}

				cx := (float64(row[0]) + float64(c)) * fStride
				cy := (float64(row[1]) + float64(r)) * fStride
				bw := math.Exp(float64(row[2])) * fStride
				bh := math.Exp(float64(row[3])) * fStride
				if region, ok := unmap.cxcywh(cx, cy, bw, bh, score, name); ok {
					candidates = append(candidates, region)
				}
			}
		}
	}
	return nms(candidates, m.iouThreshold), nil
}

func (m *YOLOModel) decodeYOLOv8(data []float32, d1, d2 int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	channelFirst, err := isYOLOv8ChannelFirst(d1, d2, len(m.labels))
	if err != nil {
		return nil, err
	}

	n, attrs, propStep, attrStep := d1, d2, d2, 1
	if channelFirst {
		attrs, n, propStep, attrStep = d1, d2, 1, d2
	}
	if n == 0 {
		return nil, nil
	}
	numClasses := attrs - 4

	var candidates []imagor.DetectorRegion
	for i := range n {
		base := i * propStep
		bestClass, score := bestClassScoreStrided(data, base+4*attrStep, numClasses, attrStep)
		if bestClass < 0 || score < m.scoreThreshold {
			continue
		}
		name, ok := m.matchClass(bestClass)
		if !ok {
			continue
		}
		if region, ok := unmap.cxcywh(
			float64(data[base]),
			float64(data[base+attrStep]),
			float64(data[base+2*attrStep]),
			float64(data[base+3*attrStep]),
			score,
			name,
		); ok {
			candidates = append(candidates, region)
		}
	}
	return nms(candidates, m.iouThreshold), nil
}

func (m *YOLOModel) decodeYOLOv5(data []float32, n, attrs int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs < 6 {
		return nil, fmt.Errorf("yolo: yolov5 output requires at least 6 attributes per proposal, got %d", attrs)
	}
	if n == 0 {
		return nil, nil
	}

	var candidates []imagor.DetectorRegion
	for i := range n {
		off := i * attrs
		row := data[off : off+attrs]
		bestClass, score, ok := scoreWithObjectness(row, m.scoreThreshold)
		if !ok {
			continue
		}
		name, ok := m.matchClass(bestClass)
		if !ok {
			continue
		}
		if region, ok := unmap.cxcywh(
			float64(row[0]), float64(row[1]), float64(row[2]), float64(row[3]),
			score, name,
		); ok {
			candidates = append(candidates, region)
		}
	}
	return nms(candidates, m.iouThreshold), nil
}

func (m *YOLOModel) decodeYOLOv10(data []float32, n, attrs int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs != 6 {
		return nil, fmt.Errorf("yolo: yolov10 output requires 6 attributes per detection, got %d", attrs)
	}
	if n == 0 {
		return nil, nil
	}

	var regions []imagor.DetectorRegion
	for i := range n {
		off := i * 6
		score := float64(data[off+4])
		if !isFinite(score) || score < m.scoreThreshold {
			continue
		}
		rawClass := float64(data[off+5])
		if !isFinite(rawClass) {
			continue
		}
		rounded := math.Round(rawClass)
		if rounded < 0 || rounded > float64(math.MaxInt32) {
			continue
		}
		name, ok := m.matchClass(int(rounded))
		if !ok {
			continue
		}
		if region, ok := unmap.xyxy(
			float64(data[off]), float64(data[off+1]),
			float64(data[off+2]), float64(data[off+3]),
			score, name,
		); ok {
			regions = append(regions, region)
		}
	}

	sortRegionsByScore(regions)
	return regions, nil
}

func detectYOLOTypeFromShape(shape []int64, inputSize, numLabels int) (YOLOType, error) {
	var d1, d2 int64
	switch len(shape) {
	case 3:
		if shape[0] >= 0 && shape[0] != 1 {
			return YOLOAuto, fmt.Errorf("yolo: unsupported batch size %d in output shape %v (expected 1)", shape[0], shape)
		}
		d1, d2 = shape[1], shape[2]
	case 2:
		d1, d2 = shape[0], shape[1]
	default:
		return YOLOAuto, fmt.Errorf("yolo: unsupported output tensor shape %v (expected 2D or 3D)", shape)
	}

	if d1 < 0 && d2 < 0 {
		return YOLOAuto, nil
	}
	if d1 >= 0 && d2 >= 0 && d1 < 5 && d2 < 5 {
		return YOLOAuto, fmt.Errorf("yolo: unsupported output tensor shape %v", shape)
	}

	g3 := int64(gridCellCount(inputSize, inputSize, yoloxStrides3))
	g4 := int64(gridCellCount(inputSize, inputSize, yoloxStrides4))
	isSingleAnchorGrid := d1 > 0 && ((g3 > 0 && d1 == g3) || (g4 > 0 && d1 == g4))
	isMultiAnchorGrid := d1 > 0 && ((g3 > 0 && d1 == 3*g3) || (g4 > 0 && d1 == 3*g4))

	if d2 == 6 && !isSingleAnchorGrid && !isMultiAnchorGrid &&
		(d1 < 0 || d1 < 5 || d1 >= 6) &&
		!(numLabels > 0 && d1 == int64(4+numLabels)) {
		return YOLOv10, nil
	}
	if d2 == 5 && (d1 < 5 || d1 > d2) {
		return YOLOv8, nil
	}
	if d1 >= 5 && (d2 < 5 || d2 > d1) {
		return YOLOv8, nil
	}
	if d2 >= 5 && (d1 < 5 || d1 > d2) {
		if isSingleAnchorGrid {
			if numLabels > 0 && d2 == int64(4+numLabels) {
				return YOLOv8, nil
			}
			return YOLOX, nil
		}
		if isMultiAnchorGrid {
			return YOLOv5, nil
		}
		if numLabels > 0 && d2 == int64(4+numLabels) {
			return YOLOv8, nil
		}
		return YOLOv5, nil
	}
	if d1 >= 5 && d1 == d2 {
		return YOLOv8, nil
	}
	return YOLOAuto, fmt.Errorf("yolo: unsupported output tensor shape %v", shape)
}

func gridCellCount(w, h int, strides []int) int {
	if w <= 0 || h <= 0 {
		return 0
	}
	total := 0
	for _, s := range strides {
		if w%s != 0 || h%s != 0 {
			return 0
		}
		total += (w / s) * (h / s)
	}
	return total
}

func isYOLOv8ChannelFirst(d1, d2, numLabels int) (bool, error) {
	switch {
	case d1 < 5 && d2 < 5:
		return false, fmt.Errorf("yolo: yolov8 output requires at least 5 attributes, got shape [%d, %d]", d1, d2)
	case d2 < 5:
		return true, nil
	case d1 < 5:
		return false, nil
	case numLabels > 0 && d1 == 4+numLabels && d2 != 4+numLabels:
		return true, nil
	case numLabels > 0 && d2 == 4+numLabels && d1 != 4+numLabels:
		return false, nil
	default:
		return d1 <= d2, nil
	}
}

func bestClassScoreStrided(data []float32, start, count, step int) (int, float64) {
	bestClass := -1
	bestScore := math.Inf(-1)
	for c := range count {
		s := float64(data[start+c*step])
		if isFinite(s) && s > bestScore {
			bestScore = s
			bestClass = c
		}
	}
	return bestClass, bestScore
}

func scoreWithObjectness(row []float32, threshold float64) (int, float64, bool) {
	obj := float64(row[4])
	if !isFinite(obj) || obj <= 0 {
		return -1, 0, false
	}
	bestClass, bestProb := bestClassScoreStrided(row, 5, len(row)-5, 1)
	if bestClass < 0 {
		return -1, 0, false
	}
	score := obj * bestProb
	if !isFinite(score) || score < threshold {
		return -1, 0, false
	}
	return bestClass, score, true
}

type boxUnmapper struct {
	padLeft float64
	padTop  float64
	invW    float64
	invH    float64
}

func newBoxUnmapper(meta PreprocessMeta) boxUnmapper {
	scaleX, scaleY := meta.ScaleX, meta.ScaleY
	if scaleX <= 0 {
		scaleX = 1
	}
	if scaleY <= 0 {
		scaleY = 1
	}
	return boxUnmapper{
		padLeft: meta.PadLeft,
		padTop:  meta.PadTop,
		invW:    1 / (scaleX * float64(meta.SrcWidth)),
		invH:    1 / (scaleY * float64(meta.SrcHeight)),
	}
}

func (u boxUnmapper) xyxy(x1, y1, x2, y2, score float64, name string) (imagor.DetectorRegion, bool) {
	return normalizeRegion(
		(x1-u.padLeft)*u.invW,
		(y1-u.padTop)*u.invH,
		(x2-u.padLeft)*u.invW,
		(y2-u.padTop)*u.invH,
		score,
		name,
	)
}

func (u boxUnmapper) cxcywh(cx, cy, bw, bh, score float64, name string) (imagor.DetectorRegion, bool) {
	hw, hh := bw/2, bh/2
	return u.xyxy(cx-hw, cy-hh, cx+hw, cy+hh, score, name)
}
