package imagoronnx

import (
	"math"
	"testing"

	"github.com/cshum/imagoronnx/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestYuNetPrepare(t *testing.T) {
	t.Run("dynamic top-left pad to multiple of 32", func(t *testing.T) {
		m := NewYuNetModel()
		// 50x33 RGB -> pads to 64x64
		buf := make([]byte, 50*33*3)
		buf[0], buf[1], buf[2] = 10, 20, 30 // (0,0) RGB=(10,20,30)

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
		// BGR channel order, unnormalized [0, 255]
		assert.Equal(t, float32(30), tensors[0].Float32[0])
		assert.Equal(t, float32(20), tensors[0].Float32[plane])
		assert.Equal(t, float32(10), tensors[0].Float32[2*plane])
		// Zero-padded outside 50x33
		assert.Equal(t, float32(0), tensors[0].Float32[50])
		assert.Equal(t, float32(0), tensors[0].Float32[33*64])
	})

	t.Run("maxInputSize downscales preserving aspect ratio", func(t *testing.T) {
		m := NewYuNetModel(WithYuNetMaxInputSize(100))
		buf := make([]byte, 200*100*3)

		tensors, meta, err := m.Prepare(buf, 200, 100, 3)
		require.NoError(t, err)
		// 200x100 -> 100x50 -> pads to 128x64
		assert.Equal(t, []int64{1, 3, 64, 128}, tensors[0].Shape)
		assert.Equal(t, 200, meta.SrcWidth)
		assert.Equal(t, 100, meta.SrcHeight)
		assert.Equal(t, 128, meta.InputWidth)
		assert.Equal(t, 64, meta.InputHeight)
		assert.InDelta(t, 0.5, meta.ScaleX, 1e-6)
		assert.InDelta(t, 0.5, meta.ScaleY, 1e-6)
	})

	t.Run("fixed canvas downscales larger input and pads smaller input", func(t *testing.T) {
		m := NewYuNetModel()
		m.fixedWidth = 640
		m.fixedHeight = 640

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

	t.Run("invalid inputs rejected", func(t *testing.T) {
		m := NewYuNetModel()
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
		ScaleX:      0.5, // 200 -> 100
		ScaleY:      0.5, // 100 -> 50
	}

	makeOutputs := func() []ort.Tensor {
		var outs []ort.Tensor
		for _, s := range yunetStrides {
			cols := meta.InputWidth / s
			rows := meta.InputHeight / s
			cells := rows * cols
			outs = append(outs,
				ort.Tensor{Name: "cls_" + itoa(s), Shape: []int64{1, int64(cells), 1}, Float32: make([]float32, cells)},
				ort.Tensor{Name: "obj_" + itoa(s), Shape: []int64{1, int64(cells), 1}, Float32: make([]float32, cells)},
				ort.Tensor{Name: "bbox_" + itoa(s), Shape: []int64{1, int64(cells), 4}, Float32: make([]float32, cells*4)},
			)
		}
		return outs
	}

	outs := makeOutputs()
	// Place a detection on stride 16 at cell (r=1, c=3) -> cols=128/16=8, idx=11:
	// dx=0.5, dy=0.5 => cx = 3.5*16 = 56, cy = 1.5*16 = 24
	// dw=ln(2), dh=ln(1) => bw = 32, bh = 16
	// In canvas coords: x1=40, x2=72, y1=16, y2=32
	// Undo scale 0.5 -> orig coords: x1=80, x2=144, y1=32, y2=64
	// Normalized (200x100): Left=0.40, Right=0.72, Top=0.32, Bottom=0.64
	// Score: sqrt(0.81 * 1.0) = 0.9
	idx16 := 1*8 + 3
	outs[3].Float32[idx16] = 0.81 // cls_16
	outs[4].Float32[idx16] = 1.5  // obj_16 clamped to 1.0
	outs[5].Float32[idx16*4+0] = 0.5
	outs[5].Float32[idx16*4+1] = 0.5
	outs[5].Float32[idx16*4+2] = float32(math.Log(2))
	outs[5].Float32[idx16*4+3] = 0

	// Add a lower-score overlapping duplicate on stride 32 that NMS should suppress.
	// cols=4, cell (r=0, c=1) idx=1: cx=(1+0.75)*32=56, cy=(0+0.75)*32=24, bw=32, bh=16
	outs[6].Float32[1] = 0.64 // cls_32 -> sqrt(0.64*0.64)=0.64
	outs[7].Float32[1] = 0.64 // obj_32
	outs[8].Float32[1*4+0] = 0.75
	outs[8].Float32[1*4+1] = 0.75
	outs[8].Float32[1*4+2] = 0
	outs[8].Float32[1*4+3] = float32(math.Log(0.5))

	// Add a below-threshold candidate (sqrt(0.25*0.25)=0.25 < 0.6) on stride 8.
	outs[0].Float32[0] = 0.25
	outs[1].Float32[0] = 0.25

	// Add a NaN bbox candidate on stride 8 that must be skipped cleanly.
	outs[0].Float32[2] = 0.95
	outs[1].Float32[2] = 0.95
	outs[2].Float32[2*4+0] = float32(math.NaN())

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

func itoa(n int) string {
	switch n {
	case 8:
		return "8"
	case 16:
		return "16"
	case 32:
		return "32"
	default:
		return ""
	}
}
