package imagorvision

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

type rtdetrSchema int

const (
	rtdetrSchemaPostprocessed rtdetrSchema = iota
	rtdetrSchemaLogits
)

var (
	rtdetrPostprocessedOutputNames = []string{"labels", "boxes", "scores"}
	rtdetrLogitsOutputNames        = []string{"logits", "pred_boxes"}
)

// RTDETROption configures an RTDETRModel.
type RTDETROption func(*RTDETRModel)

// WithRTDETRInputSize sets the square input dimension for RT-DETR / D-FINE.
// Passing 0 auto-detects static model shapes during Startup or defaults to 640.
func WithRTDETRInputSize(size int) RTDETROption {
	return func(m *RTDETRModel) {
		m.setInputSize(size)
	}
}

// WithRTDETRScoreThreshold sets the minimum confidence score in [0, 1] (default 0.5).
func WithRTDETRScoreThreshold(threshold float64) RTDETROption {
	return func(m *RTDETRModel) {
		m.setScoreThreshold(threshold)
	}
}

// WithRTDETRLabels sets a custom class label table indexed by class ID.
func WithRTDETRLabels(labels []string) RTDETROption {
	return func(m *RTDETRModel) {
		m.setLabels(labels)
	}
}

// WithRTDETRLabelsFile loads newline-delimited class labels from path during Startup.
func WithRTDETRLabelsFile(path string) RTDETROption {
	return func(m *RTDETRModel) {
		m.labelsFile = path
	}
}

// WithRTDETRClasses restricts detections to the given class names (case-insensitive).
// Passing no non-empty names disables class filtering.
func WithRTDETRClasses(classes ...string) RTDETROption {
	return func(m *RTDETRModel) {
		m.classes = normalizeClassSet(classes)
	}
}

// WithRTDETRIncludeOrigSizes controls whether Prepare emits the
// "orig_target_sizes" input tensor (auto-detected during Configure when unset).
func WithRTDETRIncludeOrigSizes(include bool) RTDETROption {
	return func(m *RTDETRModel) {
		v := include
		m.includeOrigSizes = &v
	}
}

// RTDETRModel implements Model for RT-DETR and D-FINE ONNX object detectors.
type RTDETRModel struct {
	objectConfig
	includeOrigSizes *bool
	schema           rtdetrSchema
}

// NewRTDETRModel constructs an RTDETRModel with COCO-80 labels and 640x640 input.
func NewRTDETRModel(opts ...RTDETROption) *RTDETRModel {
	m := &RTDETRModel{
		objectConfig: newObjectConfig(0.5),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	return m
}

func (m *RTDETRModel) useOrigSizes() bool {
	return m.schema == rtdetrSchemaPostprocessed && (m.includeOrigSizes == nil || *m.includeOrigSizes)
}

func detectRTDETRSchema(outputNames []string) (rtdetrSchema, bool) {
	switch {
	case slices.Contains(outputNames, "labels") &&
		slices.Contains(outputNames, "boxes") &&
		slices.Contains(outputNames, "scores"):
		return rtdetrSchemaPostprocessed, true
	case slices.Contains(outputNames, "logits") &&
		slices.Contains(outputNames, "pred_boxes"):
		return rtdetrSchemaLogits, true
	default:
		return 0, false
	}
}

// Configure validates/adopts static input shapes, loads optional label files,
// detects the ONNX input/output schema, and detects whether the model expects
// "orig_target_sizes".
func (m *RTDETRModel) Configure(info SessionInfo) error {
	if err := m.loadLabels(); err != nil {
		return err
	}

	if len(info.OutputNames) > 0 {
		schema, ok := detectRTDETRSchema(info.OutputNames)
		if !ok {
			return fmt.Errorf("rtdetr: unsupported output tensors %v (expected labels/boxes/scores or logits/pred_boxes)", info.OutputNames)
		}
		m.schema = schema
	}

	m.inputName = detectRTDETRInputName(m.schema, info.InputNames)

	if err := m.configureInputSize("rtdetr", info); err != nil {
		return err
	}

	if m.schema == rtdetrSchemaPostprocessed && m.includeOrigSizes == nil {
		hasOrig := slices.Contains(info.InputNames, "orig_target_sizes")
		m.includeOrigSizes = &hasOrig
	}
	return nil
}

func detectRTDETRInputName(schema rtdetrSchema, inputNames []string) string {
	if schema == rtdetrSchemaLogits {
		if slices.Contains(inputNames, "pixel_values") {
			return "pixel_values"
		}
		if slices.Contains(inputNames, "images") {
			return "images"
		}
		if len(inputNames) > 0 {
			return inputNames[0]
		}
		return "pixel_values"
	}
	if slices.Contains(inputNames, "images") {
		return "images"
	}
	for _, name := range inputNames {
		if name != "orig_target_sizes" {
			return name
		}
	}
	return "images"
}

// OutputNames returns the ONNX output tensor names for the detected RT-DETR / D-FINE schema.
func (m *RTDETRModel) OutputNames() []string {
	if m.schema == rtdetrSchemaLogits {
		return slices.Clone(rtdetrLogitsOutputNames)
	}
	return slices.Clone(rtdetrPostprocessedOutputNames)
}

// Prepare resizes sRGB(A) pixels to inputSize x inputSize in RGB [0, 1] NCHW
// layout and appends "orig_target_sizes" ([width, height]) when required by
// the postprocessed schema.
func (m *RTDETRModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if err := validatePixels("rtdetr", pixels, width, height, bands); err != nil {
		return nil, PreprocessMeta{}, err
	}

	size := m.effectiveInputSize()

	src := pixels
	srcBands := bands
	if width != size || height != size {
		src = resizeBilinearRGB(pixels, width, height, bands, size, size)
		srcBands = 3
	}

	useOrig := m.useOrigSizes()
	boxNormW, boxNormH := size, size
	if useOrig {
		boxNormW, boxNormH = width, height
	}

	inputName := m.effectiveInputName()

	data := pixelsToNCHW(src, size, size, srcBands, size, size, false, 1.0/255.0)
	meta := PreprocessMeta{
		SrcWidth:      width,
		SrcHeight:     height,
		InputWidth:    size,
		InputHeight:   size,
		ScaleX:        float64(size) / float64(width),
		ScaleY:        float64(size) / float64(height),
		BoxNormWidth:  boxNormW,
		BoxNormHeight: boxNormH,
	}

	tensors := []ort.Tensor{
		{
			Name:    inputName,
			Shape:   []int64{1, 3, int64(size), int64(size)},
			Float32: data,
		},
	}
	if useOrig {
		tensors = append(tensors, ort.Tensor{
			Name:  "orig_target_sizes",
			Shape: []int64{1, 2},
			Int64: []int64{int64(width), int64(height)},
		})
	}
	return tensors, meta, nil
}

// Decode converts RT-DETR / D-FINE output tensors into normalized
// DetectorRegions filtered by score threshold and class allowlist.
func (m *RTDETRModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 {
		return nil, errors.New("rtdetr: invalid preprocess metadata dimensions")
	}
	if m.schema == rtdetrSchemaLogits {
		return m.decodeLogits(outputs)
	}
	return m.decodePostprocessed(outputs, meta)
}

func (m *RTDETRModel) decodePostprocessed(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	labelsT, okL := findTensor(outputs, "labels")
	boxesT, okB := findTensor(outputs, "boxes")
	scoresT, okS := findTensor(outputs, "scores")
	if !okL || !okB || !okS {
		return nil, errors.New("rtdetr: missing required output tensors (labels, boxes, scores)")
	}
	if scoresT.Float32 == nil || boxesT.Float32 == nil {
		return nil, errors.New("rtdetr: scores and boxes tensors must be float32")
	}

	n := len(scoresT.Float32)
	if len(boxesT.Float32) < n*4 {
		return nil, fmt.Errorf("rtdetr: boxes tensor length %d is smaller than %d*4", len(boxesT.Float32), n)
	}

	var labelsInt64 []int64
	var labelsFloat32 []float32
	switch {
	case labelsT.Int64 != nil:
		if len(labelsT.Int64) < n {
			return nil, fmt.Errorf("rtdetr: labels tensor length %d is smaller than %d", len(labelsT.Int64), n)
		}
		labelsInt64 = labelsT.Int64
	case labelsT.Float32 != nil:
		if len(labelsT.Float32) < n {
			return nil, fmt.Errorf("rtdetr: labels tensor length %d is smaller than %d", len(labelsT.Float32), n)
		}
		labelsFloat32 = labelsT.Float32
	default:
		return nil, errors.New("rtdetr: labels tensor must be int64 or float32")
	}

	normW := float64(meta.BoxNormWidth)
	normH := float64(meta.BoxNormHeight)
	if normW <= 0 || normH <= 0 {
		if !m.useOrigSizes() && meta.InputWidth > 0 && meta.InputHeight > 0 {
			normW = float64(meta.InputWidth)
			normH = float64(meta.InputHeight)
		} else {
			normW = float64(meta.SrcWidth)
			normH = float64(meta.SrcHeight)
		}
	}

	var regions []imagor.DetectorRegion
	for i := range n {
		score := float64(scoresT.Float32[i])
		if !isFinite(score) || score < m.scoreThreshold {
			continue
		}

		var labelID int
		if labelsInt64 != nil {
			labelID = int(labelsInt64[i])
		} else {
			rawLabel := float64(labelsFloat32[i])
			if !isFinite(rawLabel) {
				continue
			}
			labelID = int(math.Round(rawLabel))
		}

		name, ok := m.matchClass(labelID)
		if !ok {
			continue
		}

		bOff := i * 4
		left := float64(boxesT.Float32[bOff]) / normW
		top := float64(boxesT.Float32[bOff+1]) / normH
		right := float64(boxesT.Float32[bOff+2]) / normW
		bottom := float64(boxesT.Float32[bOff+3]) / normH

		if region, ok := normalizeRegion(left, top, right, bottom, score, name); ok {
			regions = append(regions, region)
		}
	}

	sortRegionsByScore(regions)
	return regions, nil
}

func (m *RTDETRModel) decodeLogits(outputs []ort.Tensor) ([]imagor.DetectorRegion, error) {
	logitsT, okL := findTensor(outputs, "logits")
	boxesT, okB := findTensor(outputs, "pred_boxes")
	if !okL || !okB {
		return nil, errors.New("rtdetr: missing required output tensors (logits, pred_boxes)")
	}
	if logitsT.Float32 == nil || boxesT.Float32 == nil {
		return nil, errors.New("rtdetr: logits and pred_boxes tensors must be float32")
	}

	numQueries, numClasses, err := extract2DShape("rtdetr", logitsT.Shape)
	if err != nil {
		return nil, err
	}
	if numQueries <= 0 || numClasses <= 0 {
		return nil, fmt.Errorf("rtdetr: invalid logits dimensions %v", logitsT.Shape)
	}
	if numQueries > math.MaxInt/numClasses || len(logitsT.Float32) < numQueries*numClasses {
		return nil, fmt.Errorf("rtdetr: logits tensor length %d is smaller than %d*%d", len(logitsT.Float32), numQueries, numClasses)
	}
	if numQueries > math.MaxInt/4 || len(boxesT.Float32) < numQueries*4 {
		return nil, fmt.Errorf("rtdetr: pred_boxes tensor length %d is smaller than %d*4", len(boxesT.Float32), numQueries)
	}

	var regions []imagor.DetectorRegion
	for q := range numQueries {
		bOff := q * 4
		cx := float64(boxesT.Float32[bOff])
		cy := float64(boxesT.Float32[bOff+1])
		bw := float64(boxesT.Float32[bOff+2])
		bh := float64(boxesT.Float32[bOff+3])
		if !isFinite(cx) || !isFinite(cy) || !isFinite(bw) || !isFinite(bh) {
			continue
		}

		left := cx - bw/2
		top := cy - bh/2
		right := cx + bw/2
		bottom := cy + bh/2

		lOff := q * numClasses
		for c := range numClasses {
			logit := float64(logitsT.Float32[lOff+c])
			if !isFinite(logit) {
				continue
			}
			score := sigmoid(logit)
			if score < m.scoreThreshold {
				continue
			}

			name, ok := m.matchClass(c)
			if !ok {
				continue
			}

			if region, ok := normalizeRegion(left, top, right, bottom, score, name); ok {
				regions = append(regions, region)
			}
		}
	}

	sortRegionsByScore(regions)
	return regions, nil
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}
