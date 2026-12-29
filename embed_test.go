package imagorvision

import (
	"math"
	"net/http"
	"testing"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEmbedModelConfigure(t *testing.T) {
	t.Run("rejects zero inputs and multi-input models", func(t *testing.T) {
		m := NewEmbedModel()
		err := m.Configure(SessionInfo{OutputNames: []string{"image_embeds"}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no inputs")

		err = m.Configure(SessionInfo{
			InputNames:  []string{"pixel_values", "input_ids"},
			InputShapes: [][]int64{{1, 3, 224, 224}, {1, 77}},
			OutputNames: []string{"image_embeds"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "pixel_values")
		assert.Contains(t, err.Error(), "input_ids")
		assert.Contains(t, err.Error(), "vision-only")
	})

	t.Run("validates input shape and adopts static square size", func(t *testing.T) {
		m := NewEmbedModel()
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"image"},
			InputShapes:  [][]int64{{1, 3, 384, 384}},
			OutputNames:  []string{"embedding"},
			OutputShapes: [][]int64{{1, 512}},
		}))
		assert.Equal(t, "image", m.inputName)
		assert.Equal(t, 384, m.inputSize)
		assert.Equal(t, []string{"embedding"}, m.OutputNames())

		// Dynamic shape keeps default 224.
		mDyn := NewEmbedModel()
		require.NoError(t, mDyn.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{-1, 3, -1, -1}},
			OutputNames:  []string{"image_embeds"},
			OutputShapes: [][]int64{{-1, 512}},
		}))
		assert.Equal(t, 224, mDyn.inputSize)

		// Explicit input size mismatch fails; WithEmbedInputSize(0) resets to auto.
		mMismatch := NewEmbedModel(WithEmbedInputSize(224))
		err := mMismatch.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 384, 384}},
			OutputNames:  []string{"image_embeds"},
			OutputShapes: [][]int64{{1, 512}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not match")

		mReset := NewEmbedModel(WithEmbedInputSize(224), WithEmbedInputSize(0))
		require.NoError(t, mReset.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 384, 384}},
			OutputNames:  []string{"image_embeds"},
			OutputShapes: [][]int64{{1, 512}},
		}))
		assert.Equal(t, 384, mReset.inputSize)

		mMixed := NewEmbedModel()
		require.NoError(t, mMixed.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 384, -1}},
			OutputNames:  []string{"image_embeds"},
			OutputShapes: [][]int64{{1, 512}},
		}))
		assert.Equal(t, 384, mMixed.inputSize)

		mMixedMismatch := NewEmbedModel(WithEmbedInputSize(224))
		err = mMixedMismatch.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 384, -1}},
			OutputNames:  []string{"image_embeds"},
			OutputShapes: [][]int64{{1, 512}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not match")
	})

	t.Run("rejects invalid static input shapes", func(t *testing.T) {
		cases := []struct {
			name string
			info SessionInfo
			want string
		}{
			{
				name: "non-square input",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{1, 3, 224, 384}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "non-square",
			},
			{
				name: "zero batch input",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{0, 3, 224, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "batch",
			},
			{
				name: "zero channel input",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{1, 0, 224, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "channel",
			},
			{
				name: "zero spatial dimension input",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{1, 3, 0, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "zero spatial",
			},
			{
				name: "non-3 channel input",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{1, 1, 224, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "channel",
			},
			{
				name: "static batch != 1",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{2, 3, 224, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "batch",
			},
			{
				name: "non-4D input shape",
				info: SessionInfo{
					InputNames:   []string{"pixel_values"},
					InputShapes:  [][]int64{{3, 224, 224}},
					OutputNames:  []string{"image_embeds"},
					OutputShapes: [][]int64{{1, 512}},
				},
				want: "4D",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				m := NewEmbedModel()
				err := m.Configure(tc.info)
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.want)
			})
		}
	})

	t.Run("selects pooled output by priority and validates explicit output", func(t *testing.T) {
		// Hugging Face CLIP vision style: 3D last_hidden_state + 2D pooler_output.
		m := NewEmbedModel()
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 224, 224}},
			OutputNames:  []string{"last_hidden_state", "pooler_output"},
			OutputShapes: [][]int64{{1, 50, 768}, {1, 768}},
		}))
		assert.Equal(t, []string{"pooler_output"}, m.OutputNames())

		// Priority: image_embeds beats pooler_output.
		m2 := NewEmbedModel()
		require.NoError(t, m2.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 224, 224}},
			OutputNames:  []string{"pooler_output", "image_embeds"},
			OutputShapes: [][]int64{{1, 768}, {1, 512}},
		}))
		assert.Equal(t, []string{"image_embeds"}, m2.OutputNames())

		// Fallback to first 2D output when no preferred name matches.
		m3 := NewEmbedModel()
		require.NoError(t, m3.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			InputShapes:  [][]int64{{1, 3, 224, 224}},
			OutputNames:  []string{"tokens", "feat_vec"},
			OutputShapes: [][]int64{{1, 197, 768}, {1, 512}},
		}))
		assert.Equal(t, []string{"feat_vec"}, m3.OutputNames())

		// Single unknown-shape output accepted.
		m4 := NewEmbedModel()
		require.NoError(t, m4.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			OutputNames: []string{"custom_out"},
		}))
		assert.Equal(t, []string{"custom_out"}, m4.OutputNames())

		// Only 3D output rejected with list of outputs.
		m5 := NewEmbedModel()
		err := m5.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			OutputNames:  []string{"last_hidden_state"},
			OutputShapes: [][]int64{{1, 197, 768}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "last_hidden_state")

		// Explicit output that is 3D is rejected.
		m6 := NewEmbedModel(WithEmbedOutputName("last_hidden_state"))
		err = m6.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			OutputNames:  []string{"last_hidden_state", "pooler_output"},
			OutputShapes: [][]int64{{1, 197, 768}, {1, 768}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "last_hidden_state")

		m7 := NewEmbedModel(WithEmbedOutputName("missing"))
		err = m7.Configure(SessionInfo{
			InputNames:   []string{"pixel_values"},
			OutputNames:  []string{"pooler_output"},
			OutputShapes: [][]int64{{1, 768}},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "missing")
	})

	t.Run("failed Configure does not mutate model state", func(t *testing.T) {
		m := NewEmbedModel()
		err := m.Configure(SessionInfo{
			InputNames:   []string{"custom_in"},
			InputShapes:  [][]int64{{1, 3, 384, 384}},
			OutputNames:  []string{"last_hidden_state"},
			OutputShapes: [][]int64{{1, 197, 768}},
		})
		require.Error(t, err)
		assert.Equal(t, "pixel_values", m.inputName)
		assert.Equal(t, defaultAnnotatorInputSize, m.inputSize)
		assert.Equal(t, []string{"image_embeds"}, m.OutputNames())
	})

	t.Run("empty output name option resets to default", func(t *testing.T) {
		m := NewEmbedModel(
			WithEmbedOutputName("custom_out"),
			WithEmbedOutputName(""),
		)
		assert.Equal(t, "pixel_values", m.inputName)
		assert.Equal(t, []string{"image_embeds"}, m.OutputNames())
		assert.Equal(t, "", m.configuredOutputName)
	})
}

func TestEmbedModelPrepareAndDecode(t *testing.T) {
	t.Run("Prepare rejects non-empty args with 400 and builds NCHW tensor", func(t *testing.T) {
		m := NewEmbedModel(WithEmbedInputSize(4), WithEmbedPreprocess(PreprocessRaw))
		pixels := make([]byte, 4*4*3)

		_, _, err := m.Prepare(pixels, 4, 4, 3, "unexpected")
		var imgErr imagor.Error
		require.ErrorAs(t, err, &imgErr)
		assert.Equal(t, http.StatusBadRequest, imgErr.Code)

		inputs, state, err := m.Prepare(pixels, 4, 4, 3, "  ")
		require.NoError(t, err)
		assert.Nil(t, state)
		require.Len(t, inputs, 1)
		assert.Equal(t, []int64{1, 3, 4, 4}, inputs[0].Shape)
		assert.Len(t, inputs[0].Float32, 3*4*4)

		_, _, err = m.Prepare(pixels[:10], 4, 4, 3, "")
		require.Error(t, err)

		mOverflow := NewEmbedModel(WithEmbedInputSize(math.MaxInt))
		_, _, err = mOverflow.Prepare(pixels, 4, 4, 3, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "allocation limits")
	})

	t.Run("Decode L2 normalizes by default and handles zero vector and unnormalized mode", func(t *testing.T) {
		m := NewEmbedModel()
		raw, err := m.Decode([]ort.Tensor{{
			Name:    "image_embeds",
			Shape:   []int64{1, 2},
			Float32: []float32{3, 4},
		}}, nil)
		require.NoError(t, err)
		res, ok := raw.(EmbedResult)
		require.True(t, ok)
		assert.Equal(t, 2, res.Dimensions)
		require.Len(t, res.Values, 2)
		assert.InDelta(t, 0.6, float64(res.Values[0]), 1e-6)
		assert.InDelta(t, 0.8, float64(res.Values[1]), 1e-6)

		// cloneAnnotationValue isolates slice mutations on EmbedResult values.
		cloned := cloneAnnotationValue(res).(EmbedResult)
		cloned.Values[0] = 99
		assert.InDelta(t, 0.6, float64(res.Values[0]), 1e-6)

		// Zero vector must not produce NaN.
		zeroRaw, err := m.Decode([]ort.Tensor{{
			Name:    "image_embeds",
			Shape:   []int64{3},
			Float32: []float32{0, 0, 0},
		}}, nil)
		require.NoError(t, err)
		zeroRes := zeroRaw.(EmbedResult)
		assert.Equal(t, []float32{0, 0, 0}, zeroRes.Values)

		// Unnormalized returns raw values.
		mRaw := NewEmbedModel(WithEmbedNormalize(false))
		unnormRaw, err := mRaw.Decode([]ort.Tensor{{
			Name:    "image_embeds",
			Shape:   []int64{1, 2},
			Float32: []float32{3, 4},
		}}, nil)
		require.NoError(t, err)
		assert.Equal(t, EmbedResult{Dimensions: 2, Values: []float32{3, 4}}, unnormRaw)
	})

	t.Run("Decode rejects invalid tensors and non-finite elements", func(t *testing.T) {
		m := NewEmbedModel()
		badCases := []struct {
			name    string
			outputs []ort.Tensor
		}{
			{
				name:    "missing output",
				outputs: []ort.Tensor{{Name: "other", Shape: []int64{1, 2}, Float32: []float32{1, 2}}},
			},
			{
				name:    "int64 tensor",
				outputs: []ort.Tensor{{Name: "image_embeds", Shape: []int64{1, 2}, Int64: []int64{1, 2}}},
			},
			{
				name:    "3D tensor",
				outputs: []ort.Tensor{{Name: "image_embeds", Shape: []int64{1, 2, 2}, Float32: []float32{1, 2, 3, 4}}},
			},
			{
				name:    "batch size 2",
				outputs: []ort.Tensor{{Name: "image_embeds", Shape: []int64{2, 2}, Float32: []float32{1, 2, 3, 4}}},
			},
			{
				name:    "NaN value",
				outputs: []ort.Tensor{{Name: "image_embeds", Shape: []int64{1, 2}, Float32: []float32{float32(math.NaN()), 1}}},
			},
			{
				name:    "Inf value",
				outputs: []ort.Tensor{{Name: "image_embeds", Shape: []int64{1, 2}, Float32: []float32{float32(math.Inf(1)), 1}}},
			},
		}
		for _, tc := range badCases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := m.Decode(tc.outputs, nil)
				assert.Error(t, err)
			})
		}
	})
}

func TestEmbedModelMaxSide(t *testing.T) {
	assert.Equal(t, 672, NewEmbedModel().MaxSide())
	assert.Equal(t, 1152, NewEmbedModel(WithEmbedInputSize(384)).MaxSide())

	m16 := NewEmbedModel()
	require.NoError(t, m16.Configure(SessionInfo{
		InputNames:   []string{"pixel_values"},
		InputShapes:  [][]int64{{1, 3, 16, 16}},
		OutputNames:  []string{"image_embeds"},
		OutputShapes: [][]int64{{1, 512}},
	}))
	assert.Equal(t, 48, m16.MaxSide())

	m384 := NewEmbedModel()
	require.NoError(t, m384.Configure(SessionInfo{
		InputNames:   []string{"pixel_values"},
		InputShapes:  [][]int64{{1, 3, 384, 384}},
		OutputNames:  []string{"image_embeds"},
		OutputShapes: [][]int64{{1, 512}},
	}))
	assert.Equal(t, 1152, m384.MaxSide())

	assert.Equal(t, 0, NewEmbedModel(WithEmbedInputSize(math.MaxInt)).MaxSide())
	assert.Equal(t, 0, NewEmbedModel(WithEmbedInputSize(math.MaxInt/annotatorMaxSideFactor+1)).MaxSide())
	maxSafe := math.MaxInt / annotatorMaxSideFactor
	assert.Equal(t, maxSafe*annotatorMaxSideFactor, NewEmbedModel(WithEmbedInputSize(maxSafe)).MaxSide())
}
