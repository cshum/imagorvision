package imagorvision

import (
	"encoding/json"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestClassifyActivationParsing(t *testing.T) {
	assert.Equal(t, "softmax", ActivationSoftmax.String())
	assert.Equal(t, "sigmoid", ActivationSigmoid.String())
	assert.Equal(t, "none", ActivationNone.String())
	assert.Equal(t, "activation(99)", ClassifyActivation(99).String())

	for _, tc := range []struct {
		raw  string
		want ClassifyActivation
	}{
		{raw: "", want: ActivationSoftmax},
		{raw: "softmax", want: ActivationSoftmax},
		{raw: " SIGMOID ", want: ActivationSigmoid},
		{raw: "None", want: ActivationNone},
	} {
		got, err := parseClassifyActivation(tc.raw)
		require.NoError(t, err)
		assert.Equal(t, tc.want, got)
	}

	_, err := parseClassifyActivation("tanh")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tanh")
}

func TestClassifyModelConfigure(t *testing.T) {
	t.Run("loads labels file, adopts input shape, and selects preferred output", func(t *testing.T) {
		labelsPath := filepath.Join(t.TempDir(), "labels.txt")
		require.NoError(t, os.WriteFile(labelsPath, []byte("cat\n\n dog \nbird\n"), 0o600))

		m := NewClassifyModel(WithClassifyLabelsFile(labelsPath))
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"input"},
			InputShapes:  [][]int64{{1, 3, 299, 299}},
			OutputNames:  []string{"features", "logits"},
			OutputShapes: [][]int64{{1, 7, 7, 1024}, {1, 3}},
		}))
		assert.Equal(t, "input", m.inputName)
		assert.Equal(t, 299, m.inputSize)
		assert.Equal(t, []string{"logits"}, m.OutputNames())
		assert.Equal(t, []string{"cat", "dog", "bird"}, m.labels)
	})

	t.Run("fails on missing labels file and multi-input model", func(t *testing.T) {
		m := NewClassifyModel(WithClassifyLabelsFile("/nonexistent/labels.txt"))
		err := m.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			OutputNames: []string{"logits"},
		})
		require.Error(t, err)

		m2 := NewClassifyModel()
		err = m2.Configure(SessionInfo{
			InputNames:  []string{"pixel_values", "attention_mask"},
			OutputNames: []string{"logits"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "vision-only")
	})

	t.Run("in-memory labels override labels file", func(t *testing.T) {
		m := NewClassifyModel(
			WithClassifyLabelsFile("/nonexistent/labels.txt"),
			WithClassifyLabels([]string{"alpha", "beta"}),
		)
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 224, 224}},
			OutputNames:  []string{"probs"},
			OutputShapes: [][]int64{{1, 2}},
		}))
		assert.Equal(t, []string{"alpha", "beta"}, m.labels)
		assert.Equal(t, []string{"probs"}, m.OutputNames())
	})

	t.Run("failed Configure does not mutate model state", func(t *testing.T) {
		labelsPath := filepath.Join(t.TempDir(), "labels.txt")
		require.NoError(t, os.WriteFile(labelsPath, []byte("cat\ndog\n"), 0o600))

		m := NewClassifyModel(
			WithClassifyLabels([]string{"initial"}),
			WithClassifyLabelsFile(labelsPath),
		)
		err := m.Configure(SessionInfo{
			InputNames:   []string{"custom_in"},
			InputShapes:  [][]int64{{1, 3, 299, 299}},
			OutputNames:  []string{"hidden"},
			OutputShapes: [][]int64{{1, 10, 768}},
		})
		require.Error(t, err)
		assert.Equal(t, []string{"initial"}, m.labels)
		assert.Equal(t, "pixel_values", m.inputName)
		assert.Equal(t, defaultAnnotatorInputSize, m.inputSize)
		assert.Equal(t, []string{"logits"}, m.OutputNames())
	})

	t.Run("empty output name option resets to default", func(t *testing.T) {
		m := NewClassifyModel(
			WithClassifyOutputName("custom_out"),
			WithClassifyOutputName(""),
		)
		assert.Equal(t, "pixel_values", m.inputName)
		assert.Equal(t, []string{"logits"}, m.OutputNames())
		assert.Equal(t, "", m.configuredOutputName)
	})
}

func TestClassifyModelPrepare(t *testing.T) {
	m := NewClassifyModel(WithClassifyInputSize(4), WithClassifyTopK(3))
	pixels := make([]byte, 4*4*3)

	t.Run("empty args uses configured default topK", func(t *testing.T) {
		inputs, state, err := m.Prepare(pixels, 4, 4, 3, "")
		require.NoError(t, err)
		assert.Equal(t, 3, state)
		require.Len(t, inputs, 1)
		assert.Equal(t, []int64{1, 3, 4, 4}, inputs[0].Shape)
	})

	t.Run("valid top_k args override default", func(t *testing.T) {
		for _, tc := range []struct {
			args string
			want int
		}{
			{args: "1", want: 1},
			{args: " 7 ", want: 7},
			{args: "1000", want: 1000},
		} {
			_, state, err := m.Prepare(pixels, 4, 4, 3, tc.args)
			require.NoError(t, err)
			assert.Equal(t, tc.want, state)
		}
	})

	t.Run("invalid args return 400 imagor.Error", func(t *testing.T) {
		for _, bad := range []string{"0", "-1", "1001", "abc", "2.5", "3,0.5"} {
			_, _, err := m.Prepare(pixels, 4, 4, 3, bad)
			var imgErr imagor.Error
			require.ErrorAs(t, err, &imgErr, "args=%q", bad)
			assert.Equal(t, http.StatusBadRequest, imgErr.Code, "args=%q", bad)
		}
	})

	t.Run("overflowing input size returns error instead of panicking", func(t *testing.T) {
		mOverflow := NewClassifyModel(WithClassifyInputSize(math.MaxInt))
		_, _, err := mOverflow.Prepare(pixels, 4, 4, 3, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "allocation limits")
	})
}

func TestClassifyModelDecode(t *testing.T) {
	t.Run("softmax handles large logits without overflow, sorts deterministically, and rounds to 4 decimals", func(t *testing.T) {
		m := NewClassifyModel(
			WithClassifyLabels([]string{"cat", "dog", "bird"}),
			WithClassifyTopK(5),
		)
		raw, err := m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 3},
			Float32: []float32{1000, 1001, 1000},
		}}, 2)
		require.NoError(t, err)

		preds, ok := raw.([]ClassifyPrediction)
		require.True(t, ok)
		require.Len(t, preds, 2)
		// exp(1)/(exp(1)+2) ~= 0.5761, exp(0)/(exp(1)+2) ~= 0.2119
		// Tie between class 0 ("cat") and class 2 ("bird") breaks by ascending class ID -> "cat".
		assert.Equal(t, "dog", preds[0].Name)
		assert.InDelta(t, 0.5761, preds[0].Score, 1e-4)
		assert.Equal(t, "cat", preds[1].Name)
		assert.InDelta(t, 0.2119, preds[1].Score, 1e-4)
	})

	t.Run("sigmoid activation for multi-label models", func(t *testing.T) {
		m := NewClassifyModel(
			WithClassifyActivation(ActivationSigmoid),
			WithClassifyLabels([]string{"indoor", "outdoor", "night"}),
		)
		raw, err := m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 3},
			Float32: []float32{50, 0, -50},
		}}, 3)
		require.NoError(t, err)

		preds := raw.([]ClassifyPrediction)
		require.Len(t, preds, 3)
		assert.Equal(t, ClassifyPrediction{Name: "indoor", Score: 1}, preds[0])
		assert.Equal(t, ClassifyPrediction{Name: "outdoor", Score: 0.5}, preds[1])
		assert.Equal(t, ClassifyPrediction{Name: "night", Score: 0}, preds[2])
	})

	t.Run("none activation preserves raw scores and falls back to class_N labels", func(t *testing.T) {
		m := NewClassifyModel(WithClassifyActivation(ActivationNone))
		raw, err := m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{2},
			Float32: []float32{0.12345, 0.87654},
		}}, 2)
		require.NoError(t, err)

		preds := raw.([]ClassifyPrediction)
		assert.Equal(t, []ClassifyPrediction{
			{Name: "class_1", Score: 0.8765},
			{Name: "class_0", Score: 0.1235},
		}, preds)
	})

	t.Run("none activation with negative logits returns top-K by default and filters when threshold 0 is explicit", func(t *testing.T) {
		tensor := []ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 3},
			Float32: []float32{-0.2, -0.8, -1.5},
		}}

		mDefault := NewClassifyModel(
			WithClassifyActivation(ActivationNone),
			WithClassifyLabels([]string{"a", "b", "c"}),
		)
		raw, err := mDefault.Decode(tensor, 2)
		require.NoError(t, err)
		assert.Equal(t, []ClassifyPrediction{
			{Name: "a", Score: -0.2},
			{Name: "b", Score: -0.8},
		}, raw)

		mExplicitZero := NewClassifyModel(
			WithClassifyActivation(ActivationNone),
			WithClassifyScoreThreshold(0),
		)
		rawZero, err := mExplicitZero.Decode(tensor, 2)
		require.NoError(t, err)
		predsZero := rawZero.([]ClassifyPrediction)
		require.NotNil(t, predsZero)
		assert.Empty(t, predsZero)

		rawNegZero, err := mDefault.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1},
			Float32: []float32{-0.00001},
		}}, 1)
		require.NoError(t, err)
		predsNegZero := rawNegZero.([]ClassifyPrediction)
		require.Len(t, predsNegZero, 1)
		assert.False(t, math.Signbit(predsNegZero[0].Score), "tiny negative score must round to +0, not -0")
	})

	t.Run("threshold filtering returns non-nil empty slice for JSON []", func(t *testing.T) {
		m := NewClassifyModel(
			WithClassifyActivation(ActivationNone),
			WithClassifyScoreThreshold(0.9),
		)
		raw, err := m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 2},
			Float32: []float32{0.2, 0.5},
		}}, 5)
		require.NoError(t, err)

		preds, ok := raw.([]ClassifyPrediction)
		require.True(t, ok)
		require.NotNil(t, preds)
		assert.Empty(t, preds)

		b, err := json.Marshal(preds)
		require.NoError(t, err)
		assert.Equal(t, "[]", string(b))
	})

	t.Run("rejects NaN and Inf logits", func(t *testing.T) {
		m := NewClassifyModel()
		_, err := m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 2},
			Float32: []float32{float32(math.NaN()), 1},
		}}, 2)
		assert.Error(t, err)

		_, err = m.Decode([]ort.Tensor{{
			Name:    "logits",
			Shape:   []int64{1, 2},
			Float32: []float32{float32(math.Inf(-1)), 1},
		}}, 2)
		assert.Error(t, err)
	})

	t.Run("topK option ignores non-positive and clamps to maxClassifyTopK", func(t *testing.T) {
		m := NewClassifyModel(WithClassifyTopK(0), WithClassifyTopK(-5))
		assert.Equal(t, defaultClassifyTopK, m.topK)

		m2 := NewClassifyModel(WithClassifyTopK(5000))
		assert.Equal(t, maxClassifyTopK, m2.topK)
	})
}

func TestClassifyModelMaxSide(t *testing.T) {
	assert.Equal(t, 672, NewClassifyModel().MaxSide())
	assert.Equal(t, 1152, NewClassifyModel(WithClassifyInputSize(384)).MaxSide())

	m16 := NewClassifyModel()
	require.NoError(t, m16.Configure(SessionInfo{
		InputNames:   []string{"pixel_values"},
		InputShapes:  [][]int64{{1, 3, 16, 16}},
		OutputNames:  []string{"logits"},
		OutputShapes: [][]int64{{1, 10}},
	}))
	assert.Equal(t, 48, m16.MaxSide())

	m384 := NewClassifyModel()
	require.NoError(t, m384.Configure(SessionInfo{
		InputNames:   []string{"pixel_values"},
		InputShapes:  [][]int64{{1, 3, 384, 384}},
		OutputNames:  []string{"logits"},
		OutputShapes: [][]int64{{1, 10}},
	}))
	assert.Equal(t, 1152, m384.MaxSide())

	assert.Equal(t, 0, NewClassifyModel(WithClassifyInputSize(math.MaxInt)).MaxSide())
}
