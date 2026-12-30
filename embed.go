package imagorvision

import (
	"math"
	"net/http"
	"slices"
	"strings"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
)

var _ imagor.MetadataAnnotatorMaxSide = (*EmbedModel)(nil)

var embedPreferredOutputs = []string{
	"image_embeds",
	"image_features",
	"pooler_output",
	"embedding",
	"embeddings",
}

// EmbedResult holds the embedding vector returned by EmbedModel on /meta requests.
type EmbedResult struct {
	Dimensions int       `json:"dimensions"`
	Values     []float32 `json:"values"`
}

// EmbedOption configures an EmbedModel.
type EmbedOption func(*EmbedModel)

// WithEmbedInputSize sets the square input dimension for the embedding model.
// Passing 0 auto-detects static model shapes during Startup or defaults to 224.
func WithEmbedInputSize(size int) EmbedOption {
	return func(m *EmbedModel) {
		m.setInputSize(size)
	}
}

// WithEmbedPreprocess sets the image resize and normalization preset (default PreprocessCLIP).
func WithEmbedPreprocess(preset PreprocessPreset) EmbedOption {
	return func(m *EmbedModel) {
		m.setPreprocess(preset)
	}
}

// WithEmbedNormalize controls L2 unit normalization of output vectors (default true).
func WithEmbedNormalize(normalize bool) EmbedOption {
	return func(m *EmbedModel) {
		m.normalize = normalize
	}
}

// WithEmbedOutputName selects a specific ONNX output tensor by name.
func WithEmbedOutputName(name string) EmbedOption {
	return func(m *EmbedModel) {
		m.setOutputName(name)
	}
}

// EmbedModel implements AnnotatorModel, ModelConfigurator, and
// imagor.MetadataAnnotatorMaxSide for single-input ONNX image embedding models
// (such as CLIP vision encoders, SigLIP, and DINOv2).
type EmbedModel struct {
	imageModelConfig
	normalize bool
}

// NewEmbedModel creates an EmbedModel with default CLIP preprocessing, L2
// normalization enabled, and 224x224 fallback input size.
func NewEmbedModel(opts ...EmbedOption) *EmbedModel {
	m := &EmbedModel{
		imageModelConfig: newImageModelConfig(PreprocessCLIP, "image_embeds"),
		normalize:        true,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(m)
		}
	}
	return m
}

// Configure validates the model's single image input and selects the pooled
// embedding output tensor.
func (m *EmbedModel) Configure(info SessionInfo) error {
	return m.configure("imagorvision: embed", info, embedPreferredOutputs)
}

// MaxSide implements imagor.MetadataAnnotatorMaxSide by requesting 3x the
// effective input size on the long side, or 0 if it overflows int.
func (m *EmbedModel) MaxSide() int {
	return m.maxSide()
}

// OutputNames returns the ONNX output tensor name fetched during inference.
func (m *EmbedModel) OutputNames() []string {
	return []string{m.outputName}
}

func (m *EmbedModel) canonicalArgs(args string) (string, error) {
	if strings.TrimSpace(args) != "" {
		return "", imagor.NewError("embed takes no arguments", http.StatusBadRequest)
	}
	return "", nil
}

// Prepare validates args and pixels and builds a normalized NCHW float32 input tensor.
func (m *EmbedModel) Prepare(pixels []byte, width, height, bands int, args string) ([]ort.Tensor, any, error) {
	if _, err := m.canonicalArgs(args); err != nil {
		return nil, nil, err
	}
	tensors, err := m.prepareImageTensor("imagorvision: embed", pixels, width, height, bands)
	if err != nil {
		return nil, nil, err
	}
	return tensors, nil, nil
}

// Decode extracts the embedding vector and optionally applies L2 normalization.
func (m *EmbedModel) Decode(outputs []ort.Tensor, _ any) (any, error) {
	raw, err := extract1DFloatVector("imagorvision: embed", outputs, m.outputName)
	if err != nil {
		return nil, err
	}
	vals := slices.Clone(raw)
	if m.normalize {
		var sumSq float64
		for _, v := range vals {
			fv := float64(v)
			sumSq += fv * fv
		}
		norm := math.Sqrt(sumSq)
		if norm > 0 && isFinite(norm) {
			for i, v := range vals {
				vals[i] = float32(float64(v) / norm)
			}
		}
	}
	return EmbedResult{
		Dimensions: len(vals),
		Values:     vals,
	}, nil
}
