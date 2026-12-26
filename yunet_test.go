package imagorvision

import (
	"fmt"
	"math"
	"testing"

	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestYuNetPrepare(t *testing.T) {
	t.Run("dynamic top-left pad to multiple of 32", func(t *testing.T) {
		m := NewYuNetModel()
		buf := make([]byte, 50*33*3)
		buf[0], buf[1], buf[2] = 10, 20, 30

		tensors, meta, err := m.Prepare(buf, 50, 33, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)

		assert.Equal(t, "input", tensors[0].Name)
		assert.Equal(t, []int64{1, 3, 64, 64}, tensors[0].Shape)
		assert.Equal(t, PreprocessMeta{
			SrcWidth:    50,
			SrcHeight:   33,
			InputWidth:  64,
			InputHeight: 64,
			ScaleX:      1,
			ScaleY:      1,
		}, meta)

		plane := 64 * 64
		assert.Equal(t, float32(30), tensors[0].Float32[0])
		assert.Equal(t, float32(20), tensors[0].Float32[plane])
		assert.Equal(t, float32(10), tensors[0].Float32[2*plane])
		assert.Equal(t, float32(0), tensors[0].Float32[50])
		assert.Equal(t, float32(0), tensors[0].Float32[33*64])
	})

	t.Run("maxInputSize downscales preserving aspect ratio", func(t *testing.T) {
		m := NewYuNetModel(WithYuNetMaxInputSize(100))
		buf := make([]byte, 200*100*3)

		tensors, meta, err := m.Prepare(buf, 200, 100, 3)
		require.NoError(t, err)
		assert.Equal(t, []int64{1, 3, 64, 128}, tensors[0].Shape)
		assert.Equal(t, 200, meta.SrcWidth)
		assert.Equal(t, 100, meta.SrcHeight)
		assert.Equal(t, 128, meta.InputWidth)
		assert.Equal(t, 64, meta.InputHeight)
		assert.InDelta(t, 0.5, meta.ScaleX, 1e-6)
		assert.InDelta(t, 0.5, meta.ScaleY, 1e-6)
	})

	t.Run("fixed canvas from Configure downscales larger input and pads smaller input", func(t *testing.T) {
		m := NewYuNetModel()
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:  []string{"input"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
		}))

		small := make([]byte, 400*300*3)
		tensors, meta, err := m.Prepare(small, 400, 300, 3)
		require.NoError(t, err)
		assert.Equal(t, []int64{1, 3, 640, 640}, tensors[0].Shape)
		assert.Equal(t, 1.0, meta.ScaleX)
		assert.Equal(t, 1.0, meta.ScaleY)

		large := make([]byte, 1280*640*3)
		tensors, meta, err = m.Prepare(large, 1280, 640, 3)
		require.NoError(t, err)
		assert.Equal(t, []int64{1, 3, 640, 640}, tensors[0].Shape)
		assert.InDelta(t, 0.5, meta.ScaleX, 1e-6)
		assert.InDelta(t, 0.5, meta.ScaleY, 1e-6)
	})

	t.Run("Configure rejects overflowing static input shape", func(t *testing.T) {
		m := NewYuNetModel()
		err := m.Configure(SessionInfo{
			InputNames:  []string{"input"},
			InputShapes: [][]int64{{1, 3, math.MaxInt64 / 2, math.MaxInt64 / 2}},
		})
		assert.Error(t, err)
	})

	t.Run("invalid inputs and threshold guards", func(t *testing.T) {
		m := NewYuNetModel(
			WithYuNetScoreThreshold(math.NaN()),
			WithYuNetScoreThreshold(-0.1),
			WithYuNetScoreThreshold(1.5),
			WithYuNetIoUThreshold(math.NaN()),
			WithYuNetIoUThreshold(-0.1),
			WithYuNetIoUThreshold(1.5),
		)
		assert.Equal(t, 0.6, m.scoreThreshold)
		assert.Equal(t, 0.3, m.iouThreshold)

		_, _, err := m.Prepare(nil, 0, 10, 3)
		assert.Error(t, err)
		_, _, err = m.Prepare(make([]byte, 10), 10, 10, 3)
		assert.Error(t, err)
	})
}

func TestYuNetDecode(t *testing.T) {
	m := NewYuNetModel(WithYuNetScoreThreshold(0.6), WithYuNetIoUThreshold(0.3))
	meta := PreprocessMeta{
		SrcWidth:    200,
		SrcHeight:   100,
		InputWidth:  128,
		InputHeight: 64,
		ScaleX:      0.5,
		ScaleY:      0.5,
	}

	makeOutputs := func() []ort.Tensor {
		var outs []ort.Tensor
		for _, h := range yunetHeads {
			cols := meta.InputWidth / h.stride
			rows := meta.InputHeight / h.stride
			cells := rows * cols
			outs = append(outs,
				ort.Tensor{Name: fmt.Sprintf("cls_%d", h.stride), Shape: []int64{1, int64(cells), 1}, Float32: make([]float32, cells)},
				ort.Tensor{Name: fmt.Sprintf("obj_%d", h.stride), Shape: []int64{1, int64(cells), 1}, Float32: make([]float32, cells)},
				ort.Tensor{Name: fmt.Sprintf("bbox_%d", h.stride), Shape: []int64{1, int64(cells), 4}, Float32: make([]float32, cells*4)},
			)
		}
		return outs
	}

	outs := makeOutputs()
	// Stride 16 cell (r=1, c=3), cols=8 -> canvas box [40,16,72,32] -> normalized [0.40,0.32,0.72,0.64], score=0.9
	idx16 := 1*8 + 3
	outs[3].Float32[idx16] = 0.81
	outs[4].Float32[idx16] = 1.5
	outs[5].Float32[idx16*4+0] = 0.5
	outs[5].Float32[idx16*4+1] = 0.5
	outs[5].Float32[idx16*4+2] = float32(math.Log(2))
	outs[5].Float32[idx16*4+3] = 0

	// Overlapping lower-score duplicate on stride 32 suppressed by NMS
	outs[6].Float32[1] = 0.64
	outs[7].Float32[1] = 0.64
	outs[8].Float32[1*4+0] = 0.75
	outs[8].Float32[1*4+1] = 0.75
	outs[8].Float32[1*4+2] = 0
	outs[8].Float32[1*4+3] = float32(math.Log(0.5))

	// Below-threshold candidate on stride 8
	outs[0].Float32[0] = 0.25
	outs[1].Float32[0] = 0.25

	// NaN bbox candidate on stride 8
	outs[0].Float32[2] = 0.95
	outs[1].Float32[2] = 0.95
	outs[2].Float32[2*4+0] = float32(math.NaN())

	// +Inf logit candidate on stride 8 must be skipped, not clamped to 1.0
	outs[0].Float32[3] = float32(math.Inf(1))
	outs[1].Float32[3] = 0.95
	outs[2].Float32[3*4+0] = 0.5
	outs[2].Float32[3*4+1] = 0.5
	outs[2].Float32[3*4+2] = 1.0
	outs[2].Float32[3*4+3] = 1.0

	regions, err := m.Decode(outs, meta)
	require.NoError(t, err)
	require.Len(t, regions, 1)

	r := regions[0]
	assert.Equal(t, "face", r.Name)
	assert.InDelta(t, 0.9, r.Score, 1e-4)
	assert.InDelta(t, 0.40, r.Left, 1e-5)
	assert.InDelta(t, 0.32, r.Top, 1e-5)
	assert.InDelta(t, 0.72, r.Right, 1e-5)
	assert.InDelta(t, 0.64, r.Bottom, 1e-5)

	t.Run("missing output tensor errors", func(t *testing.T) {
		_, err := m.Decode(outs[:3], meta)
		assert.Error(t, err)
	})
}

func TestDefaultYuNetModelBytesReturnsCopy(t *testing.T) {
	b := DefaultYuNetModelBytes()
	require.NotEmpty(t, b)
	orig := b[0]
	b[0] ^= 0xff
	assert.Equal(t, orig, DefaultYuNetModelBytes()[0])
}
