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

func (m *ObjectModel) useOrigSizes() bool {
	return m.rtdetrSchema == rtdetrSchemaPostprocessed && (m.includeOrigSizes == nil || *m.includeOrigSizes)
}

func hasRTDETROutputs(outputNames []string) bool {
	_, ok := detectRTDETRSchema(outputNames)
	return ok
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

func (m *ObjectModel) configureRTDETR(info SessionInfo) error {
	if len(info.OutputNames) > 0 {
		schema, ok := detectRTDETRSchema(info.OutputNames)
		if !ok {
			return fmt.Errorf("rtdetr: unsupported output tensors %v (expected labels/boxes/scores or logits/pred_boxes)", info.OutputNames)
		}
		m.rtdetrSchema = schema
	}

	m.inputName = detectRTDETRInputName(m.rtdetrSchema, info.InputNames)

	if err := m.configureInputSize("rtdetr", info); err != nil {
		return err
	}

	if m.rtdetrSchema == rtdetrSchemaPostprocessed && m.includeOrigSizes == nil {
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

func (m *ObjectModel) rtdetrOutputNames() []string {
	if m.rtdetrSchema == rtdetrSchemaLogits {
		return slices.Clone(rtdetrLogitsOutputNames)
	}
	return slices.Clone(rtdetrPostprocessedOutputNames)
}

func (m *ObjectModel) prepareRTDETR(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if err := validatePixels("rtdetr", pixels, width, height, bands); err != nil {
		return nil, PreprocessMeta{}, err
	}

	size := m.effectiveInputSize()
	total, ok := tensorBufferLen(size, size)
	if !ok {
		return nil, PreprocessMeta{}, fmt.Errorf("rtdetr: input tensor dimensions %dx%d exceed allocation limits", size, size)
	}

	data := make([]float32, total)
	writeResizedNCHW(data, size, size, 0, 0, size, size, pixels, width, height, bands, false, 1.0/255.0)

	meta := PreprocessMeta{
		SrcWidth:    width,
		SrcHeight:   height,
		InputWidth:  size,
		InputHeight: size,
		ScaleX:      float64(size) / float64(width),
		ScaleY:      float64(size) / float64(height),
	}

	tensors := []ort.Tensor{
		{
			Name:    m.effectiveInputName(),
			Shape:   []int64{1, 3, int64(size), int64(size)},
			Float32: data,
		},
	}
	if m.useOrigSizes() {
		tensors = append(tensors, ort.Tensor{
			Name:  "orig_target_sizes",
			Shape: []int64{1, 2},
			Int64: []int64{int64(width), int64(height)},
		})
	}
	return tensors, meta, nil
}

func (m *ObjectModel) decodeRTDETR(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 {
		return nil, errors.New("rtdetr: invalid preprocess metadata dimensions")
	}
	if m.rtdetrSchema == rtdetrSchemaLogits {
		return m.decodeRTDETRLogits(outputs)
	}
	return m.decodeRTDETRPostprocessed(outputs, meta)
}

func (m *ObjectModel) decodeRTDETRPostprocessed(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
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

	normW, normH := float64(meta.SrcWidth), float64(meta.SrcHeight)
	if !m.useOrigSizes() && meta.InputWidth > 0 && meta.InputHeight > 0 {
		normW = float64(meta.InputWidth)
		normH = float64(meta.InputHeight)
	}

	thresh := m.effectiveScoreThreshold()
	var regions []imagor.DetectorRegion
	for i := range n {
		score := float64(scoresT.Float32[i])
		if !isFinite(score) || score < thresh {
			continue
		}

		var (
			labelID int
			ok      bool
		)
		if labelsInt64 != nil {
			labelID, ok = parseInt64ClassID(labelsInt64[i])
		} else {
			labelID, ok = parseFloatClassID(labelsFloat32[i])
		}
		if !ok {
			continue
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

func (m *ObjectModel) decodeRTDETRLogits(outputs []ort.Tensor) ([]imagor.DetectorRegion, error) {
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

	thresh := m.effectiveScoreThreshold()
	hasLogitFloor := thresh > 0 && thresh < 1
	var logitFloor float64
	if hasLogitFloor {
		logitFloor = math.Log(thresh/(1-thresh)) - 1e-6
	}

	var regions []imagor.DetectorRegion
	for q := range numQueries {
		bOff := q * 4
		cx := float64(boxesT.Float32[bOff])
		cy := float64(boxesT.Float32[bOff+1])
		bw := float64(boxesT.Float32[bOff+2])
		bh := float64(boxesT.Float32[bOff+3])
		if !isFinite(cx) || !isFinite(cy) || !isFinite(bw) || !isFinite(bh) || bw <= 0 || bh <= 0 {
			continue
		}

		left := cx - bw/2
		top := cy - bh/2
		right := cx + bw/2
		bottom := cy + bh/2

		lOff := q * numClasses
		for c := range numClasses {
			logit := float64(logitsT.Float32[lOff+c])
			if !isFinite(logit) || (hasLogitFloor && logit < logitFloor) {
				continue
			}
			score := sigmoid(logit)
			if score < thresh {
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
