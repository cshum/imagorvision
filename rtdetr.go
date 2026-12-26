package imagoronnx

import (
	"bufio"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/cshum/imagor"
	"github.com/cshum/imagoronnx/ort"
)

var rtdetrOutputNames = []string{"labels", "boxes", "scores"}

// RTDETROption configures an RTDETRModel.
type RTDETROption func(*RTDETRModel)

// WithRTDETRInputSize sets the square input dimension for RT-DETR / D-FINE (default 640).
func WithRTDETRInputSize(size int) RTDETROption {
	return func(m *RTDETRModel) {
		if size > 0 {
			m.inputSize = size
		}
	}
}

// WithRTDETRScoreThreshold sets the minimum confidence score (default 0.5).
func WithRTDETRScoreThreshold(threshold float64) RTDETROption {
	return func(m *RTDETRModel) {
		if threshold > 0 {
			m.scoreThreshold = threshold
		}
	}
}

// WithRTDETRLabels sets a custom class label table indexed by class ID.
func WithRTDETRLabels(labels []string) RTDETROption {
	return func(m *RTDETRModel) {
		if len(labels) > 0 {
			cp := make([]string, len(labels))
			copy(cp, labels)
			m.labels = cp
			m.labelsFile = ""
		}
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
// "orig_target_sizes" input tensor (default true for standard RT-DETR / D-FINE exports).
func WithRTDETRIncludeOrigSizes(include bool) RTDETROption {
	return func(m *RTDETRModel) {
		m.includeOrigSizes = include
		m.origSizesConfigured = true
	}
}

// RTDETRModel implements Model for RT-DETR and D-FINE ONNX object detectors.
type RTDETRModel struct {
	inputSize           int
	scoreThreshold      float64
	labels              []string
	labelsFile          string
	classes             map[string]struct{}
	includeOrigSizes    bool
	origSizesConfigured bool
}

// NewRTDETRModel constructs an RTDETRModel with COCO-80 labels and 640x640 input.
func NewRTDETRModel(opts ...RTDETROption) *RTDETRModel {
	labels := make([]string, len(cocoLabels))
	copy(labels, cocoLabels)
	m := &RTDETRModel{
		inputSize:        640,
		scoreThreshold:   0.5,
		labels:           labels,
		includeOrigSizes: true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	return m
}

func (m *RTDETRModel) configureSession(sess *ort.Session) error {
	if m.labelsFile != "" {
		loaded, err := loadLabelsFile(m.labelsFile)
		if err != nil {
			return err
		}
		m.labels = loaded
	}
	if !m.origSizesConfigured {
		hasOrig := false
		for _, name := range sess.InputNames() {
			if name == "orig_target_sizes" {
				hasOrig = true
				break
			}
		}
		m.includeOrigSizes = hasOrig
	}
	return nil
}

// OutputNames returns the standard RT-DETR / D-FINE output tensor names.
func (m *RTDETRModel) OutputNames() []string {
	out := make([]string, len(rtdetrOutputNames))
	copy(out, rtdetrOutputNames)
	return out
}

// Prepare resizes sRGB(A) pixels to inputSize x inputSize in RGB [0, 1] NCHW
// layout and optionally appends "orig_target_sizes" ([height, width]).
func (m *RTDETRModel) Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error) {
	if width <= 0 || height <= 0 || bands < 3 {
		return nil, PreprocessMeta{}, fmt.Errorf("rtdetr: invalid image dimensions %dx%dx%d", width, height, bands)
	}
	if len(pixels) < width*height*bands {
		return nil, PreprocessMeta{}, fmt.Errorf("rtdetr: pixel buffer too short (%d < %d)", len(pixels), width*height*bands)
	}

	size := m.inputSize
	if size <= 0 {
		size = 640
	}

	src := pixels
	srcBands := bands
	if width != size || height != size {
		src = resizeBilinearRGB(pixels, width, height, bands, size, size)
		srcBands = 3
	}

	data := pixelsToNCHW(src, size, size, srcBands, size, size, false, 1.0/255.0)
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
			Name:    "images",
			Shape:   []int64{1, 3, int64(size), int64(size)},
			Float32: data,
		},
	}
	if m.includeOrigSizes {
		tensors = append(tensors, ort.Tensor{
			Name:  "orig_target_sizes",
			Shape: []int64{1, 2},
			Int64: []int64{int64(height), int64(width)},
		})
	}
	return tensors, meta, nil
}

// Decode converts RT-DETR / D-FINE (labels, boxes, scores) tensors into
// normalized DetectorRegions filtered by score threshold and class allowlist.
func (m *RTDETRModel) Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error) {
	if meta.SrcWidth <= 0 || meta.SrcHeight <= 0 {
		return nil, errors.New("rtdetr: invalid preprocess metadata dimensions")
	}

	byName := make(map[string]ort.Tensor, len(outputs))
	for _, t := range outputs {
		byName[t.Name] = t
	}
	labelsT, okL := byName["labels"]
	boxesT, okB := byName["boxes"]
	scoresT, okS := byName["scores"]
	if !okL || !okB || !okS {
		return nil, errors.New("rtdetr: missing required output tensors (labels, boxes, scores)")
	}

	n := len(scoresT.Float32)
	if len(boxesT.Float32) < n*4 {
		return nil, fmt.Errorf("rtdetr: boxes tensor length %d is smaller than %d*4", len(boxesT.Float32), n)
	}

	var labelIDs []int
	switch {
	case labelsT.Int64 != nil:
		if len(labelsT.Int64) < n {
			return nil, fmt.Errorf("rtdetr: labels tensor length %d is smaller than %d", len(labelsT.Int64), n)
		}
		labelIDs = make([]int, n)
		for i := range n {
			labelIDs[i] = int(labelsT.Int64[i])
		}
	case labelsT.Float32 != nil:
		if len(labelsT.Float32) < n {
			return nil, fmt.Errorf("rtdetr: labels tensor length %d is smaller than %d", len(labelsT.Float32), n)
		}
		labelIDs = make([]int, n)
		for i := range n {
			labelIDs[i] = int(math.Round(float64(labelsT.Float32[i])))
		}
	default:
		return nil, errors.New("rtdetr: labels tensor must be int64 or float32")
	}

	normW := float64(meta.SrcWidth)
	normH := float64(meta.SrcHeight)
	if !m.includeOrigSizes && meta.InputWidth > 0 && meta.InputHeight > 0 {
		normW = float64(meta.InputWidth)
		normH = float64(meta.InputHeight)
	}

	var regions []imagor.DetectorRegion
	for i := range n {
		score := float64(scoresT.Float32[i])
		if !isFinite(score) || score < m.scoreThreshold {
			continue
		}

		name := m.labelForID(labelIDs[i])
		if len(m.classes) > 0 {
			if _, ok := m.classes[strings.ToLower(name)]; !ok {
				continue
			}
		}

		bOff := i * 4
		x1 := float64(boxesT.Float32[bOff])
		y1 := float64(boxesT.Float32[bOff+1])
		x2 := float64(boxesT.Float32[bOff+2])
		y2 := float64(boxesT.Float32[bOff+3])
		if !isFinite(x1) || !isFinite(y1) || !isFinite(x2) || !isFinite(y2) {
			continue
		}

		left := clamp01(x1 / normW)
		top := clamp01(y1 / normH)
		right := clamp01(x2 / normW)
		bottom := clamp01(y2 / normH)
		if right <= left || bottom <= top {
			continue
		}

		regions = append(regions, imagor.DetectorRegion{
			Left:   left,
			Top:    top,
			Right:  right,
			Bottom: bottom,
			Score:  math.Round(score*10000) / 10000,
			Name:   name,
		})
	}

	sort.SliceStable(regions, func(i, j int) bool {
		return regions[i].Score > regions[j].Score
	})
	return regions, nil
}

func (m *RTDETRModel) labelForID(id int) string {
	if id >= 0 && id < len(m.labels) {
		return m.labels[id]
	}
	return fmt.Sprintf("class_%d", id)
}

func loadLabelsFile(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("rtdetr: open labels file %q: %w", path, err)
	}
	defer f.Close()

	var labels []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line != "" {
			labels = append(labels, line)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("rtdetr: read labels file %q: %w", path, err)
	}
	if len(labels) == 0 {
		return nil, fmt.Errorf("rtdetr: labels file %q is empty", path)
	}
	return labels, nil
}

func normalizeClassSet(classes []string) map[string]struct{} {
	var set map[string]struct{}
	for _, raw := range classes {
		for _, part := range strings.Split(raw, ",") {
			trimmed := strings.ToLower(strings.TrimSpace(part))
			if trimmed == "" {
				continue
			}
			if set == nil {
				set = make(map[string]struct{})
			}
			set[trimmed] = struct{}{}
		}
	}
	return set
}
