package imagorvision

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

var (
	yoloxStrides3  = []int{8, 16, 32}
	yoloxStrides4  = []int{8, 16, 32, 64}
	yoloxLetterbox = letterboxSpec{padVal: 114, centered: false, bgr: true, scale: 1.0}
	yoloLetterbox  = letterboxSpec{padVal: 114, centered: true, bgr: false, scale: 1.0 / 255.0}
)

func (m *ObjectModel) configureYOLO(info SessionInfo) error {
	if len(info.InputNames) > 0 && info.InputNames[0] != "" {
		m.inputName = info.InputNames[0]
	}
	if len(info.OutputNames) > 0 && info.OutputNames[0] != "" {
		m.outputName = info.OutputNames[0]
	}

	if err := m.configureInputSize("yolo", info); err != nil {
		return err
	}

	if m.objectType != ObjectAuto {
		m.resolvedType = m.objectType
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

func (m *ObjectModel) prepareYOLO(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if err := validatePixels("yolo", pixels, width, height, bands); err != nil {
		return nil, PreprocessMeta{}, err
	}

	size := m.effectiveInputSize()
	if _, ok := tensorBufferLen(size, size); !ok {
		return nil, PreprocessMeta{}, fmt.Errorf("yolo: input tensor dimensions %dx%d exceed allocation limits", size, size)
	}

	spec := yoloLetterbox
	if m.resolvedType == ObjectYOLOX {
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

func (m *ObjectModel) decodeYOLO(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 {
		return nil, errors.New("yolo: invalid preprocess metadata dimensions")
	}

	outName := m.effectiveOutputName()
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
	if variant == ObjectAuto {
		inputSize := meta.InputWidth
		if inputSize <= 0 {
			inputSize = m.effectiveInputSize()
		}
		detected, err := detectYOLOTypeFromShape(outT.Shape, inputSize, len(m.labels))
		if err != nil {
			return nil, err
		}
		if detected == ObjectYOLOX {
			return nil, errors.New("yolo: runtime output shape matched YOLOX, but model was not configured as YOLOX before preprocessing; set WithObjectType(ObjectYOLOX) or -vision-object-type yolox")
		}
		variant = detected
	}

	unmap := newBoxUnmapper(meta)
	switch variant {
	case ObjectYOLOX:
		return m.decodeYOLOX(outT.Float32, d1, d2, meta, unmap)
	case ObjectYOLOv8:
		return m.decodeYOLOv8(outT.Float32, d1, d2, unmap)
	case ObjectYOLOv5:
		return m.decodeYOLOv5(outT.Float32, d1, d2, unmap)
	case ObjectYOLOv10:
		return m.decodeYOLOv10(outT.Float32, d1, d2, unmap)
	default:
		return nil, fmt.Errorf("yolo: unsupported variant %s", variant)
	}
}

func (m *ObjectModel) decodeYOLOX(data []float32, n, attrs int, meta PreprocessMeta, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs < 6 {
		return nil, fmt.Errorf("yolo: yolox output requires at least 6 attributes per proposal, got %d", attrs)
	}
	inputW, inputH := meta.InputWidth, meta.InputHeight
	if inputW <= 0 || inputH <= 0 {
		inputW = m.effectiveInputSize()
		inputH = inputW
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

	thresh := m.effectiveScoreThreshold()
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
				bestClass, score, ok := scoreWithObjectness(row, thresh)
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

func (m *ObjectModel) decodeYOLOv8(data []float32, d1, d2 int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	channelFirst, err := isYOLOv8ChannelFirst(d1, d2, len(m.labels))
	if err != nil {
		return nil, err
	}

	thresh := m.effectiveScoreThreshold()
	var candidates []imagor.DetectorRegion

	if channelFirst {
		attrs, n := d1, d2
		if n == 0 {
			return nil, nil
		}
		numClasses := attrs - 4
		thresh32 := float32(thresh)

		const tileSize = 256
		var (
			bestScore [tileSize]float32
			bestClass [tileSize]int
		)

		for tileStart := 0; tileStart < n; tileStart += tileSize {
			tileLen := min(tileSize, n-tileStart)
			for i := range tileLen {
				bestClass[i] = -1
				bestScore[i] = thresh32
			}
			for c := range numClasses {
				clsRow := data[(4+c)*n+tileStart : (4+c)*n+tileStart+tileLen]
				for i, s := range clsRow {
					if s >= bestScore[i] && (bestClass[i] < 0 || s > bestScore[i]) && !math.IsInf(float64(s), 0) {
						bestScore[i] = s
						bestClass[i] = c
					}
				}
			}
			for i := range tileLen {
				c := bestClass[i]
				if c < 0 {
					continue
				}
				score := float64(bestScore[i])
				if score < thresh {
					continue
				}
				name, ok := m.matchClass(c)
				if !ok {
					continue
				}
				idx := tileStart + i
				if region, ok := unmap.cxcywh(
					float64(data[idx]),
					float64(data[n+idx]),
					float64(data[2*n+idx]),
					float64(data[3*n+idx]),
					score,
					name,
				); ok {
					candidates = append(candidates, region)
				}
			}
		}
		return nms(candidates, m.iouThreshold), nil
	}

	n, attrs := d1, d2
	if n == 0 {
		return nil, nil
	}
	for i := range n {
		row := data[i*attrs : (i+1)*attrs]
		bestClass, score := bestClassScore(row[4:])
		if bestClass < 0 || score < thresh {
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

func (m *ObjectModel) decodeYOLOv5(data []float32, n, attrs int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs < 6 {
		return nil, fmt.Errorf("yolo: yolov5 output requires at least 6 attributes per proposal, got %d", attrs)
	}
	if n == 0 {
		return nil, nil
	}

	thresh := m.effectiveScoreThreshold()
	var candidates []imagor.DetectorRegion
	for i := range n {
		row := data[i*attrs : (i+1)*attrs]
		bestClass, score, ok := scoreWithObjectness(row, thresh)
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

func (m *ObjectModel) decodeYOLOv10(data []float32, n, attrs int, unmap boxUnmapper) ([]imagor.DetectorRegion, error) {
	if attrs != 6 {
		return nil, fmt.Errorf("yolo: yolov10 output requires 6 attributes per detection, got %d", attrs)
	}
	if n == 0 {
		return nil, nil
	}

	thresh := m.effectiveScoreThreshold()
	var regions []imagor.DetectorRegion
	for i := range n {
		off := i * 6
		score := float64(data[off+4])
		if !isFinite(score) || score < thresh {
			continue
		}
		classID, ok := parseFloatClassID(data[off+5])
		if !ok {
			continue
		}
		name, ok := m.matchClass(classID)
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

func detectYOLOTypeFromShape(shape []int64, inputSize, numLabels int) (ObjectType, error) {
	var d1, d2 int64
	switch len(shape) {
	case 3:
		if shape[0] >= 0 && shape[0] != 1 {
			return ObjectAuto, fmt.Errorf("yolo: unsupported batch size %d in output shape %v (expected 1)", shape[0], shape)
		}
		d1, d2 = shape[1], shape[2]
	case 2:
		d1, d2 = shape[0], shape[1]
	default:
		return ObjectAuto, fmt.Errorf("yolo: unsupported output tensor shape %v (expected 2D or 3D)", shape)
	}

	if d1 < 0 && d2 < 0 {
		return ObjectAuto, nil
	}
	if d1 >= 0 && d2 >= 0 && d1 < 5 && d2 < 5 {
		return ObjectAuto, fmt.Errorf("yolo: unsupported output tensor shape %v", shape)
	}

	g3 := int64(gridCellCount(inputSize, inputSize, yoloxStrides3))
	g4 := int64(gridCellCount(inputSize, inputSize, yoloxStrides4))
	isSingleAnchorGrid := d1 > 0 && ((g3 > 0 && d1 == g3) || (g4 > 0 && d1 == g4))
	isMultiAnchorGrid := d1 > 0 && ((g3 > 0 && d1 == 3*g3) || (g4 > 0 && d1 == 3*g4))
	isV8Attrs := func(d int64) bool { return numLabels > 0 && d == int64(4+numLabels) }

	switch {
	case d2 == 6 && !isSingleAnchorGrid && !isMultiAnchorGrid && !isV8Attrs(d1):
		return ObjectYOLOv10, nil
	case d2 == 5 && (d1 < 5 || d1 > d2):
		return ObjectYOLOv8, nil
	case d1 >= 5 && (d2 < 5 || d2 > d1):
		return ObjectYOLOv8, nil
	case d2 >= 5 && (d1 < 5 || d1 > d2):
		switch {
		case isMultiAnchorGrid:
			return ObjectYOLOv5, nil
		case isV8Attrs(d2):
			return ObjectYOLOv8, nil
		case d1 < 0:
			return ObjectAuto, nil
		case isSingleAnchorGrid:
			return ObjectYOLOX, nil
		default:
			return ObjectYOLOv5, nil
		}
	case d1 >= 5 && d1 == d2:
		return ObjectYOLOv8, nil
	default:
		return ObjectAuto, fmt.Errorf("yolo: unsupported output tensor shape %v", shape)
	}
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

func bestClassScore(scores []float32) (int, float64) {
	bestClass := -1
	bestScore := math.Inf(-1)
	for c, raw := range scores {
		s := float64(raw)
		if isFinite(s) && s > bestScore {
			bestScore = s
			bestClass = c
		}
	}
	return bestClass, bestScore
}

func scoreWithObjectness(row []float32, threshold float64) (int, float64, bool) {
	obj := float64(row[4])
	if !isFinite(obj) || obj <= 0 || obj < threshold {
		return -1, 0, false
	}
	bestClass, bestProb := bestClassScore(row[5:])
	if bestClass < 0 {
		return -1, 0, false
	}
	score := obj * bestProb
	if !isFinite(score) || score < threshold {
		return -1, 0, false
	}
	return bestClass, score, true
}
