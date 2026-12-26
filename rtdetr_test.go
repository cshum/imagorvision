package imagorvision

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCOCOLabelsCount(t *testing.T) {
	assert.Len(t, cocoLabels, 80)
	assert.Equal(t, "person", cocoLabels[0])
	assert.Equal(t, "car", cocoLabels[2])
	assert.Equal(t, "toothbrush", cocoLabels[79])
}

func newTestRTDETR(opts ...ObjectOption) *ObjectModel {
	all := make([]ObjectOption, 0, len(opts)+1)
	all = append(all, WithObjectType(ObjectRTDETR))
	all = append(all, opts...)
	return NewObjectModel(all...)
}

func TestRTDETRPrepare(t *testing.T) {
	t.Run("standard two-input RGB normalized with width,height orig_target_sizes", func(t *testing.T) {
		m := newTestRTDETR(WithObjectInputSize(4))
		// 4x2 non-square RGB image filled with (255, 128, 0)
		buf := make([]byte, 4*2*3)
		for i := 0; i < len(buf); i += 3 {
			buf[i] = 255
			buf[i+1] = 128
			buf[i+2] = 0
		}
		tensors, meta, err := m.Prepare(buf, 4, 2, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 2)

		assert.Equal(t, "images", tensors[0].Name)
		assert.Equal(t, []int64{1, 3, 4, 4}, tensors[0].Shape)
		plane := 16
		assert.InDelta(t, 1.0, tensors[0].Float32[0], 1e-5)
		assert.InDelta(t, 128.0/255.0, tensors[0].Float32[plane], 1e-5)
		assert.InDelta(t, 0.0, tensors[0].Float32[2*plane], 1e-5)

		assert.Equal(t, "orig_target_sizes", tensors[1].Name)
		assert.Equal(t, []int64{1, 2}, tensors[1].Shape)
		assert.Equal(t, []int64{4, 2}, tensors[1].Int64)

		assert.Equal(t, PreprocessMeta{
			SrcWidth:    4,
			SrcHeight:   2,
			InputWidth:  4,
			InputHeight: 4,
			ScaleX:      1,
			ScaleY:      2,
		}, meta)
	})

	t.Run("single-input mode omits orig_target_sizes", func(t *testing.T) {
		m := newTestRTDETR(WithObjectInputSize(4), WithObjectIncludeOrigSizes(false))
		buf := make([]byte, 8*6*3)
		tensors, meta, err := m.Prepare(buf, 8, 6, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "images", tensors[0].Name)
		assert.Equal(t, 4, meta.InputWidth)
		assert.Equal(t, 4, meta.InputHeight)
	})
}

func TestRTDETRConfigure(t *testing.T) {
	t.Run("adopts static square input shape when unconfigured", func(t *testing.T) {
		m := newTestRTDETR()
		err := m.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, 512, 512}, {1, 2}},
		})
		require.NoError(t, err)
		assert.Equal(t, 512, m.inputSize)
		assert.True(t, m.useOrigSizes())
	})

	t.Run("accepts matching explicit input size and rejects mismatch", func(t *testing.T) {
		mMatch := newTestRTDETR(WithObjectInputSize(512))
		err := mMatch.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 512, 512}},
		})
		require.NoError(t, err)
		assert.False(t, mMatch.useOrigSizes())

		mMismatch := newTestRTDETR(WithObjectInputSize(640))
		err = mMismatch.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 512, 512}},
		})
		assert.Error(t, err)
	})

	t.Run("rejects static non-square and overflowing input shapes", func(t *testing.T) {
		m := newTestRTDETR()
		err := m.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 480, 640}},
		})
		assert.Error(t, err)

		mOverflow := newTestRTDETR()
		err = mOverflow.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, math.MaxInt64 / 2, math.MaxInt64 / 2}},
		})
		assert.Error(t, err)
	})

	t.Run("loads labels file via Configure without mutating defaults", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "labels.txt")
		require.NoError(t, os.WriteFile(p, []byte("widget\ngadget\n"), 0o600))

		m := newTestRTDETR(WithObjectLabelsFile(p))
		err := m.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, -1, -1}, {1, 2}},
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"widget", "gadget"}, m.labels)
		assert.Equal(t, "person", cocoLabels[0])

		mBad := newTestRTDETR(WithObjectLabelsFile(filepath.Join(dir, "missing.txt")))
		assert.Error(t, mBad.Configure(SessionInfo{}))
	})

	t.Run("explicit includeOrigSizes overrides auto-detection", func(t *testing.T) {
		m := newTestRTDETR(WithObjectIncludeOrigSizes(true))
		err := m.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
		})
		require.NoError(t, err)
		assert.True(t, m.useOrigSizes())
	})

	t.Run("detects Hugging Face logits schema and pixel_values input", func(t *testing.T) {
		m := newTestRTDETR(WithObjectIncludeOrigSizes(true))
		err := m.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 512, 512}},
			OutputNames: []string{"logits", "pred_boxes"},
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"logits", "pred_boxes"}, m.OutputNames())
		assert.Equal(t, 512, m.inputSize)
		assert.False(t, m.useOrigSizes())

		tensors, _, err := m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "pixel_values", tensors[0].Name)
		assert.Equal(t, []int64{1, 3, 512, 512}, tensors[0].Shape)
	})

	t.Run("detects postprocessed schema and custom non-orig input name", func(t *testing.T) {
		m := newTestRTDETR()
		err := m.Configure(SessionInfo{
			InputNames:  []string{"orig_target_sizes", "input_img"},
			InputShapes: [][]int64{{1, 2}, {1, 3, 480, 480}},
			OutputNames: []string{"labels", "boxes", "scores"},
		})
		require.NoError(t, err)
		assert.Equal(t, []string{"labels", "boxes", "scores"}, m.OutputNames())
		assert.Equal(t, 480, m.inputSize)
		assert.True(t, m.useOrigSizes())

		tensors, _, err := m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 2)
		assert.Equal(t, "input_img", tensors[0].Name)
		assert.Equal(t, "orig_target_sizes", tensors[1].Name)
	})

	t.Run("logits schema falls back to images or first input name", func(t *testing.T) {
		mImages := newTestRTDETR(WithObjectInputSize(4))
		err := mImages.Configure(SessionInfo{
			InputNames:  []string{"other", "images"},
			InputShapes: [][]int64{{1, 2}, {1, 3, -1, -1}},
			OutputNames: []string{"logits", "pred_boxes"},
		})
		require.NoError(t, err)
		tensors, _, err := mImages.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "images", tensors[0].Name)

		mFirst := newTestRTDETR(WithObjectInputSize(4))
		err = mFirst.Configure(SessionInfo{
			InputNames:  []string{"input_tensor"},
			InputShapes: [][]int64{{1, 3, 4, 4}},
			OutputNames: []string{"logits", "pred_boxes"},
		})
		require.NoError(t, err)
		tensors, _, err = mFirst.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "input_tensor", tensors[0].Name)
	})

	t.Run("rejects unsupported output tensor names", func(t *testing.T) {
		m := newTestRTDETR()
		err := m.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"output0"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "output0")
	})
}

func TestRTDETRDecode(t *testing.T) {
	meta := PreprocessMeta{
		SrcWidth:    1000,
		SrcHeight:   500,
		InputWidth:  640,
		InputHeight: 640,
	}

	t.Run("int64 labels, threshold, clamping, NaN, out-of-range class IDs, and sorting", func(t *testing.T) {
		m := newTestRTDETR(WithObjectScoreThreshold(0.5))
		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 7}, Int64: []int64{0, 2, 16, 99, 1, -1, math.MaxInt32 + 1}},
			{Name: "boxes", Shape: []int64{1, 7, 4}, Float32: []float32{
				-50, 50, 500, 600,
				100, 100, 300, 400,
				10, 10, 50, 50,
				float32(math.NaN()), 0, 100, 100,
				200, 200, 200, 300,
				10, 10, 100, 100,
				10, 10, 100, 100,
			}},
			{Name: "scores", Shape: []int64{1, 7}, Float32: []float32{0.75, 0.92, 0.3, 0.99, 0.85, 0.95, 0.95}},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 2)

		assert.Equal(t, "car", regions[0].Name)
		assert.InDelta(t, 0.92, regions[0].Score, 1e-4)
		assert.InDelta(t, 0.1, regions[0].Left, 1e-6)
		assert.InDelta(t, 0.2, regions[0].Top, 1e-6)
		assert.InDelta(t, 0.3, regions[0].Right, 1e-6)
		assert.InDelta(t, 0.8, regions[0].Bottom, 1e-6)

		assert.Equal(t, "person", regions[1].Name)
		assert.InDelta(t, 0.75, regions[1].Score, 1e-4)
		assert.Equal(t, 0.0, regions[1].Left)
		assert.InDelta(t, 0.1, regions[1].Top, 1e-6)
		assert.InDelta(t, 0.5, regions[1].Right, 1e-6)
		assert.Equal(t, 1.0, regions[1].Bottom)
	})

	t.Run("float32 labels, NaN/negative/overflow label skip, custom labels, and class allowlist", func(t *testing.T) {
		m := newTestRTDETR(
			WithObjectScoreThreshold(0.5),
			WithObjectLabels([]string{"Logo", "Product", "Watermark"}),
			WithObjectClasses(" product , WATERMARK "),
		)
		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 6}, Float32: []float32{0, 1, float32(math.NaN()), 5, -2, 1e20}},
			{Name: "boxes", Shape: []int64{1, 6, 4}, Float32: []float32{
				0, 0, 100, 100,
				200, 100, 400, 300,
				100, 100, 300, 300,
				500, 100, 700, 300,
				100, 100, 300, 300,
				100, 100, 300, 300,
			}},
			{Name: "scores", Shape: []int64{1, 6}, Float32: []float32{0.95, 0.88, 0.99, 0.91, 0.96, 0.97}},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.Equal(t, "Product", regions[0].Name)
		assert.InDelta(t, 0.88, regions[0].Score, 1e-4)
	})

	t.Run("single-input mode normalizes boxes against input dimensions", func(t *testing.T) {
		m := newTestRTDETR(WithObjectInputSize(640), WithObjectIncludeOrigSizes(false))
		_, singleMeta, err := m.Prepare(make([]byte, 1000*500*3), 1000, 500, 3)
		require.NoError(t, err)

		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 1}, Int64: []int64{0}},
			{Name: "boxes", Shape: []int64{1, 1, 4}, Float32: []float32{64, 160, 320, 480}},
			{Name: "scores", Shape: []int64{1, 1}, Float32: []float32{0.9}},
		}
		regions, err := m.Decode(outputs, singleMeta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.InDelta(t, 0.1, regions[0].Left, 1e-6)
		assert.InDelta(t, 0.25, regions[0].Top, 1e-6)
		assert.InDelta(t, 0.5, regions[0].Right, 1e-6)
		assert.InDelta(t, 0.75, regions[0].Bottom, 1e-6)
	})

	t.Run("nil scores or boxes Float32 returns error", func(t *testing.T) {
		m := newTestRTDETR()
		_, err := m.Decode([]ort.Tensor{
			{Name: "labels", Shape: []int64{1, 1}, Int64: []int64{0}},
			{Name: "boxes", Shape: []int64{1, 1, 4}, Float32: []float32{0, 0, 100, 100}},
			{Name: "scores", Shape: []int64{1, 1}, Int64: []int64{1}},
		}, meta)
		assert.Error(t, err)

		_, err = m.Decode([]ort.Tensor{
			{Name: "labels", Shape: []int64{1, 1}, Int64: []int64{0}},
			{Name: "boxes", Shape: []int64{1, 1, 4}, Int64: []int64{0, 0, 100, 100}},
			{Name: "scores", Shape: []int64{1, 1}, Float32: []float32{0.9}},
		}, meta)
		assert.Error(t, err)
	})

	t.Run("out-of-range class ID falls back to class_<id>", func(t *testing.T) {
		m := newTestRTDETR(WithObjectLabels([]string{"only_one"}))
		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 1}, Int64: []int64{7}},
			{Name: "boxes", Shape: []int64{1, 1, 4}, Float32: []float32{0, 0, 500, 250}},
			{Name: "scores", Shape: []int64{1, 1}, Float32: []float32{0.8}},
		}
		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.Equal(t, "class_7", regions[0].Name)
	})

	t.Run("score threshold option ignores out-of-range and NaN", func(t *testing.T) {
		m := newTestRTDETR(
			WithObjectScoreThreshold(math.NaN()),
			WithObjectScoreThreshold(-0.1),
			WithObjectScoreThreshold(1.5),
		)
		assert.Equal(t, 0.5, m.effectiveScoreThreshold())
	})

	t.Run("loadLabelsFile", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "labels.txt")
		require.NoError(t, os.WriteFile(p, []byte("alpha\n\n  beta \n"), 0o600))
		labels, err := loadLabelsFile(p)
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha", "beta"}, labels)

		emptyPath := filepath.Join(dir, "empty.txt")
		require.NoError(t, os.WriteFile(emptyPath, []byte("   \n\n"), 0o600))
		_, err = loadLabelsFile(emptyPath)
		assert.Error(t, err)

		_, err = loadLabelsFile(filepath.Join(dir, "missing.txt"))
		assert.Error(t, err)
	})
}

func TestRTDETRDecodeLogits(t *testing.T) {
	meta := PreprocessMeta{
		SrcWidth:    1000,
		SrcHeight:   500,
		InputWidth:  640,
		InputHeight: 640,
	}

	newLogitsModel := func(t *testing.T, opts ...ObjectOption) *ObjectModel {
		t.Helper()
		m := newTestRTDETR(opts...)
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"logits", "pred_boxes"},
		}))
		return m
	}

	t.Run("sigmoid scoring, cxcywh to xyxy, clamping, non-finite and degenerate skipping, and sorting", func(t *testing.T) {
		m := newLogitsModel(t,
			WithObjectScoreThreshold(0.5),
			WithObjectLabels([]string{"person", "bicycle", "car"}),
		)

		// 5 queries x 3 classes:
		// q0: class 0 logit=1.0 (sigmoid ~0.7311), class 2 logit=-2.0 (<0.5), box [0.5, 0.5, 0.4, 0.2] -> [0.3, 0.4, 0.7, 0.6]
		// q1: class 2 logit=3.0 (sigmoid ~0.9526), class 1 logit=NaN, box [0.1, 0.9, 0.4, 0.4] -> clamped [0.0, 0.7, 0.3, 1.0]
		// q2: class 0 logit=+Inf (skipped), class 1 logit=0.0 (sigmoid 0.5), box [0.5, 0.5, 0.2, 0.2] -> [0.4, 0.4, 0.6, 0.6]
		// q3: class 0 logit=5.0, box has NaN -> skipped
		// q4: class 0 logit=5.0, degenerate bw=0 -> skipped before class loop
		outputs := []ort.Tensor{
			{
				Name:  "logits",
				Shape: []int64{1, 5, 3},
				Float32: []float32{
					1.0, -1000.0, -2.0,
					-1.0, float32(math.NaN()), 3.0,
					float32(math.Inf(1)), 0.0, -3.0,
					5.0, -5.0, -5.0,
					5.0, -5.0, -5.0,
				},
			},
			{
				Name:  "pred_boxes",
				Shape: []int64{1, 5, 4},
				Float32: []float32{
					0.5, 0.5, 0.4, 0.2,
					0.1, 0.9, 0.4, 0.4,
					0.5, 0.5, 0.2, 0.2,
					float32(math.NaN()), 0.5, 0.2, 0.2,
					0.5, 0.5, 0.0, 0.2,
				},
			},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 3)

		assert.Equal(t, "car", regions[0].Name)
		assert.InDelta(t, 1.0/(1.0+math.Exp(-3.0)), regions[0].Score, 1e-4)
		assert.InDelta(t, 0.0, regions[0].Left, 1e-6)
		assert.InDelta(t, 0.7, regions[0].Top, 1e-6)
		assert.InDelta(t, 0.3, regions[0].Right, 1e-6)
		assert.InDelta(t, 1.0, regions[0].Bottom, 1e-6)

		assert.Equal(t, "person", regions[1].Name)
		assert.InDelta(t, 1.0/(1.0+math.Exp(-1.0)), regions[1].Score, 1e-4)
		assert.InDelta(t, 0.3, regions[1].Left, 1e-6)
		assert.InDelta(t, 0.4, regions[1].Top, 1e-6)
		assert.InDelta(t, 0.7, regions[1].Right, 1e-6)
		assert.InDelta(t, 0.6, regions[1].Bottom, 1e-6)

		assert.Equal(t, "bicycle", regions[2].Name)
		assert.InDelta(t, 0.5, regions[2].Score, 1e-4)
		assert.InDelta(t, 0.4, regions[2].Left, 1e-6)
		assert.InDelta(t, 0.4, regions[2].Top, 1e-6)
		assert.InDelta(t, 0.6, regions[2].Right, 1e-6)
		assert.InDelta(t, 0.6, regions[2].Bottom, 1e-6)
	})

	t.Run("2D logits shape, threshold 0 boundary, and class allowlist", func(t *testing.T) {
		m := newLogitsModel(t,
			WithObjectScoreThreshold(0.5),
			WithObjectLabels([]string{"Person", "Dog"}),
			WithObjectClasses(" dog "),
		)
		outputs := []ort.Tensor{
			{
				Name:    "logits",
				Shape:   []int64{2, 2},
				Float32: []float32{4.0, -4.0, -4.0, 2.0},
			},
			{
				Name:    "pred_boxes",
				Shape:   []int64{2, 4},
				Float32: []float32{0.5, 0.5, 0.2, 0.2, 0.25, 0.5, 0.1, 0.2},
			},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.Equal(t, "Dog", regions[0].Name)
		assert.InDelta(t, 1.0/(1.0+math.Exp(-2.0)), regions[0].Score, 1e-4)
		assert.InDelta(t, 0.2, regions[0].Left, 1e-6)
		assert.InDelta(t, 0.4, regions[0].Top, 1e-6)
		assert.InDelta(t, 0.3, regions[0].Right, 1e-6)
		assert.InDelta(t, 0.6, regions[0].Bottom, 1e-6)

		mZero := newLogitsModel(t, WithObjectScoreThreshold(0), WithObjectLabels([]string{"Person", "Dog"}))
		allRegions, err := mZero.Decode(outputs, meta)
		require.NoError(t, err)
		assert.Len(t, allRegions, 4)
	})

	t.Run("returns errors for missing tensors, wrong dtype, or invalid shapes", func(t *testing.T) {
		m := newLogitsModel(t)

		cases := []struct {
			name    string
			outputs []ort.Tensor
		}{
			{
				name: "missing pred_boxes",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{1, 1, 2}, Float32: []float32{1, 2}},
				},
			},
			{
				name: "non-float32 logits",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{1, 1, 2}, Int64: []int64{1, 2}},
					{Name: "pred_boxes", Shape: []int64{1, 1, 4}, Float32: []float32{0.5, 0.5, 0.2, 0.2}},
				},
			},
			{
				name: "unsupported 1D logits shape",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{2}, Float32: []float32{1, 2}},
					{Name: "pred_boxes", Shape: []int64{1, 1, 4}, Float32: []float32{0.5, 0.5, 0.2, 0.2}},
				},
			},
			{
				name: "unsupported batch size",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{2, 1, 2}, Float32: []float32{1, 2, 3, 4}},
					{Name: "pred_boxes", Shape: []int64{2, 1, 4}, Float32: make([]float32, 8)},
				},
			},
			{
				name: "zero query dimension",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{1, 0, 2}, Float32: []float32{}},
					{Name: "pred_boxes", Shape: []int64{1, 0, 4}, Float32: []float32{}},
				},
			},
			{
				name: "short logits buffer",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{1, 2, 3}, Float32: []float32{1, 2, 3}},
					{Name: "pred_boxes", Shape: []int64{1, 2, 4}, Float32: make([]float32, 8)},
				},
			},
			{
				name: "short pred_boxes buffer",
				outputs: []ort.Tensor{
					{Name: "logits", Shape: []int64{1, 2, 2}, Float32: []float32{1, 2, 3, 4}},
					{Name: "pred_boxes", Shape: []int64{1, 2, 4}, Float32: []float32{0.5, 0.5, 0.2, 0.2}},
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := m.Decode(tc.outputs, meta)
				assert.Error(t, err)
			})
		}
	})
}
