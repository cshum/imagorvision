package imagorvision

import (
	"cmp"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

var _ imagor.MetadataAnnotatorMaxSide = (*ClassifyModel)(nil)

const (
	defaultClassifyTopK = 5
	maxClassifyTopK     = 1000
)

var classifyPreferredOutputs = []string{
	"logits",
	"probabilities",
	"probs",
	"output",
	"output0",
}

// ClassifyPrediction represents one predicted class label and its score.
type ClassifyPrediction struct {
	Name  string  `json:"name"`
	Score float64 `json:"score"`
}

// ClassifyActivation selects the post-inference score activation applied to
// classification model outputs.
type ClassifyActivation int

const (
	// ActivationSoftmax converts logits into probabilities that sum to 1.
	ActivationSoftmax ClassifyActivation = iota
	// ActivationSigmoid converts each logit independently to (0, 1) for multi-label models.
	ActivationSigmoid
	// ActivationNone leaves output scores unchanged.
	ActivationNone
)

var classifyActivationNames = [...]string{
	ActivationSoftmax: "softmax",
	ActivationSigmoid: "sigmoid",
	ActivationNone:    "none",
}

// String returns the canonical lowercase name of the activation function.
func (a ClassifyActivation) String() string {
	if int(a) >= 0 && int(a) < len(classifyActivationNames) {
		return classifyActivationNames[a]
	}
	return fmt.Sprintf("activation(%d)", int(a))
}

// ClassifyOption configures a ClassifyModel.
type ClassifyOption func(*ClassifyModel)

// WithClassifyInputSize sets the square input dimension for the classifier.
// Passing 0 auto-detects static model shapes during Startup or defaults to 224.
func WithClassifyInputSize(size int) ClassifyOption {
	return func(m *ClassifyModel) {
		m.setInputSize(size)
	}
}

// WithClassifyPreprocess sets the image resize and normalization preset (default PreprocessImageNet).
func WithClassifyPreprocess(preset PreprocessPreset) ClassifyOption {
	return func(m *ClassifyModel) {
		m.setPreprocess(preset)
	}
}

// WithClassifyActivation sets the output score activation function (default ActivationSoftmax).
func WithClassifyActivation(act ClassifyActivation) ClassifyOption {
	return func(m *ClassifyModel) {
		if act >= ActivationSoftmax && act <= ActivationNone {
			m.activation = act
		}
	}
}

// WithClassifyLabels sets an in-memory class label table indexed by class ID.
func WithClassifyLabels(labels []string) ClassifyOption {
	return func(m *ClassifyModel) {
		if len(labels) > 0 {
			m.labels = slices.Clone(labels)
			m.labelsFile = ""
		}
	}
}

// WithClassifyLabelsFile loads newline-delimited class labels from path during Startup.
func WithClassifyLabelsFile(path string) ClassifyOption {
	return func(m *ClassifyModel) {
		m.labelsFile = path
	}
}

// WithClassifyTopK sets the default number of top predictions returned (default 5, max 1000).
func WithClassifyTopK(k int) ClassifyOption {
	return func(m *ClassifyModel) {
		if k > 0 {
			m.topK = min(k, maxClassifyTopK)
		}
	}
}

// WithClassifyScoreThreshold sets the minimum prediction score in [0, 1].
func WithClassifyScoreThreshold(threshold float64) ClassifyOption {
	return func(m *ClassifyModel) {
		if !math.IsNaN(threshold) && threshold >= 0 && threshold <= 1 {
			m.scoreThreshold = threshold
			m.scoreThresholdSet = true
		}
	}
}

// WithClassifyOutputName selects a specific ONNX output tensor by name.
func WithClassifyOutputName(name string) ClassifyOption {
	return func(m *ClassifyModel) {
		m.setOutputName(name)
	}
}

// ClassifyModel implements AnnotatorModel, ModelConfigurator, and
// imagor.MetadataAnnotatorMaxSide for single-input ONNX image classification
// models.
type ClassifyModel struct {
	imageModelConfig
	activation        ClassifyActivation
	labels            []string
	labelsFile        string
	topK              int
	scoreThreshold    float64
	scoreThresholdSet bool
}

// NewClassifyModel creates a ClassifyModel with ImageNet preprocessing, softmax
// activation, top-5 default predictions, and 224x224 fallback input size.
func NewClassifyModel(opts ...ClassifyOption) *ClassifyModel {
	m := &ClassifyModel{
		imageModelConfig: newImageModelConfig(PreprocessImageNet, "logits"),
		activation:       ActivationSoftmax,
		topK:             defaultClassifyTopK,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	return m
}

// MaxSide implements imagor.MetadataAnnotatorMaxSide by requesting 3x the
// effective input size on the long side, or 0 if it overflows int.
func (m *ClassifyModel) MaxSide() int {
	return m.maxSide()
}

// Configure loads optional label files, validates the single image input, and
// selects the classification output tensor.
func (m *ClassifyModel) Configure(info SessionInfo) error {
	var loadedLabels []string
	if m.labelsFile != "" {
		var err error
		loadedLabels, err = loadLabelsFile(m.labelsFile)
		if err != nil {
			return err
		}
	}
	if err := m.configure("imagorvision: classify", info, classifyPreferredOutputs); err != nil {
		return err
	}
	if loadedLabels != nil {
		m.labels = loadedLabels
	}
	return nil
}

// OutputNames returns the ONNX output tensor name fetched during inference.
func (m *ClassifyModel) OutputNames() []string {
	return []string{m.outputName}
}

func (m *ClassifyModel) parseTopK(args string) (int, error) {
	trimmed := strings.TrimSpace(args)
	if trimmed == "" {
		if m.topK > 0 {
			return m.topK, nil
		}
		return defaultClassifyTopK, nil
	}
	k, err := strconv.Atoi(trimmed)
	if err != nil || k < 1 || k > maxClassifyTopK {
		return 0, imagor.NewError(
			fmt.Sprintf("classify top_k must be an integer between 1 and %d", maxClassifyTopK),
			http.StatusBadRequest,
		)
	}
	return k, nil
}

func (m *ClassifyModel) canonicalArgs(args string) (string, error) {
	k, err := m.parseTopK(args)
	if err != nil {
		return "", err
	}
	return strconv.Itoa(k), nil
}

// Prepare parses the optional top_k argument, validates pixels, and builds a
// normalized NCHW float32 input tensor.
func (m *ClassifyModel) Prepare(pixels []byte, width, height, bands int, args string) ([]ort.Tensor, any, error) {
	topK, err := m.parseTopK(args)
	if err != nil {
		return nil, nil, err
	}
	tensors, err := m.prepareImageTensor("imagorvision: classify", pixels, width, height, bands)
	if err != nil {
		return nil, nil, err
	}
	return tensors, topK, nil
}

// Decode converts raw output scores into sorted top-K ClassifyPredictions.
func (m *ClassifyModel) Decode(outputs []ort.Tensor, state any) (any, error) {
	topK := m.topK
	if k, ok := state.(int); ok && k > 0 {
		topK = k
	} else if topK <= 0 {
		topK = defaultClassifyTopK
	}

	raw, err := extract1DFloatVector("imagorvision: classify", outputs, m.outputName)
	if err != nil {
		return nil, err
	}

	scores := activateScores(raw, m.activation)

	type scoredClass struct {
		id    int
		score float64
	}
	candidates := make([]scoredClass, 0, len(scores))
	for id, score := range scores {
		if m.scoreThresholdSet && score < m.scoreThreshold {
			continue
		}
		candidates = append(candidates, scoredClass{id: id, score: score})
	}

	slices.SortFunc(candidates, func(a, b scoredClass) int {
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		return cmp.Compare(a.id, b.id)
	})
	if len(candidates) > topK {
		candidates = candidates[:topK]
	}

	preds := make([]ClassifyPrediction, len(candidates))
	for i, c := range candidates {
		preds[i] = ClassifyPrediction{
			Name:  labelForID(m.labels, c.id),
			Score: roundScore(c.score),
		}
	}
	return preds, nil
}

func activateScores(raw []float32, act ClassifyActivation) []float64 {
	scores := make([]float64, len(raw))
	switch act {
	case ActivationSoftmax:
		maxVal := float64(raw[0])
		for _, v := range raw[1:] {
			if fv := float64(v); fv > maxVal {
				maxVal = fv
			}
		}
		var sum float64
		for i, v := range raw {
			e := math.Exp(float64(v) - maxVal)
			scores[i] = e
			sum += e
		}
		if sum > 0 && isFinite(sum) {
			for i := range scores {
				scores[i] /= sum
			}
		}
	case ActivationSigmoid:
		for i, v := range raw {
			scores[i] = sigmoid(float64(v))
		}
	default:
		for i, v := range raw {
			scores[i] = float64(v)
		}
	}
	return scores
}
