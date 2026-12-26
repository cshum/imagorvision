package imagoronnx

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cshum/imagoronnx/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCOCOLabelsCount(t *testing.T) {
	assert.Len(t, cocoLabels, 80)
	assert.Equal(t, "person", cocoLabels[0])
	assert.Equal(t, "car", cocoLabels[2])
	assert.Equal(t, "toothbrush", cocoLabels[79])
}

func TestRTDETRPrepare(t *testing.T) {
	t.Run("standard two-input RGB normalized", func(t *testing.T) {
		m := NewRTDETRModel(WithRTDETRInputSize(4))
		// 2x2 RGB solid (255, 128, 0)
		buf := []byte{
			255, 128, 0, 255, 128, 0,
			255, 128, 0, 255, 128, 0,
		}
		tensors, meta, err := m.Prepare(buf, 2, 2, 3)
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
		assert.Equal(t, []int64{2, 2}, tensors[1].Int64)

		assert.Equal(t, PreprocessMeta{
			SrcWidth:    2,
			SrcHeight:   2,
			InputWidth:  4,
			InputHeight: 4,
			ScaleX:      2,
			ScaleY:      2,
		}, meta)
	})

	t.Run("single-input mode omits orig_target_sizes", func(t *testing.T) {
		m := NewRTDETRModel(WithRTDETRInputSize(4), WithRTDETRIncludeOrigSizes(false))
		buf := make([]byte, 8*6*3)
		tensors, _, err := m.Prepare(buf, 8, 6, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "images", tensors[0].Name)
	})
}

func TestRTDETRDecode(t *testing.T) {
	meta := PreprocessMeta{
		SrcWidth:    1000,
		SrcHeight:   500,
		InputWidth:  640,
		InputHeight: 640,
	}

	t.Run("int64 labels, threshold, clamping, NaN, and sorting", func(t *testing.T) {
		m := NewRTDETRModel(WithRTDETRScoreThreshold(0.5))
		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 5}, Int64: []int64{0, 2, 16, 99, 1}},
			{Name: "boxes", Shape: []int64{1, 5, 4}, Float32: []float32{
				-50, 50, 500, 600, // clamped to [0, 0.1, 0.5, 1.0]
				100, 100, 300, 400, // car: [0.1, 0.2, 0.3, 0.8]
				10, 10, 50, 50, // below threshold
				float32(math.NaN()), 0, 100, 100, // NaN dropped
				200, 200, 200, 300, // degenerate (x1 == x2) dropped
			}},
			{Name: "scores", Shape: []int64{1, 5}, Float32: []float32{0.75, 0.92, 0.3, 0.99, 0.85}},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 2)

		// Sorted descending by score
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

	t.Run("float32 labels, custom labels, and class allowlist", func(t *testing.T) {
		m := NewRTDETRModel(
			WithRTDETRScoreThreshold(0.5),
			WithRTDETRLabels([]string{"Logo", "Product", "Watermark"}),
			WithRTDETRClasses(" product , WATERMARK "),
		)
		outputs := []ort.Tensor{
			{Name: "labels", Shape: []int64{1, 3}, Float32: []float32{0, 1, 5}},
			{Name: "boxes", Shape: []int64{1, 3, 4}, Float32: []float32{
				0, 0, 100, 100,
				200, 100, 400, 300,
				500, 100, 700, 300,
			}},
			{Name: "scores", Shape: []int64{1, 3}, Float32: []float32{0.95, 0.88, 0.91}},
		}

		regions, err := m.Decode(outputs, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.Equal(t, "Product", regions[0].Name)
		assert.InDelta(t, 0.88, regions[0].Score, 1e-4)
	})

	t.Run("out-of-range class ID falls back to class_<id>", func(t *testing.T) {
		m := NewRTDETRModel(WithRTDETRLabels([]string{"only_one"}))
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
