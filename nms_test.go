package imagoronnx

import (
	"testing"

	"github.com/cshum/imagor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIoU(t *testing.T) {
	a := imagor.DetectorRegion{Left: 0.0, Top: 0.0, Right: 0.5, Bottom: 0.5}
	assert.InDelta(t, 1.0, iou(a, a), 1e-9)

	disjoint := imagor.DetectorRegion{Left: 0.6, Top: 0.6, Right: 0.9, Bottom: 0.9}
	assert.Equal(t, 0.0, iou(a, disjoint))

	halfOverlap := imagor.DetectorRegion{Left: 0.25, Top: 0.0, Right: 0.75, Bottom: 0.5}
	// inter = 0.25*0.5 = 0.125; union = 0.25 + 0.25 - 0.125 = 0.375; iou = 1/3
	assert.InDelta(t, 1.0/3.0, iou(a, halfOverlap), 1e-9)

	empty := imagor.DetectorRegion{Left: 0.2, Top: 0.2, Right: 0.2, Bottom: 0.5}
	assert.Equal(t, 0.0, iou(a, empty))
}

func TestNMS(t *testing.T) {
	assert.Nil(t, nms(nil, 0.3))

	regions := []imagor.DetectorRegion{
		{Left: 0.1, Top: 0.1, Right: 0.4, Bottom: 0.4, Score: 0.7, Name: "face"},
		{Left: 0.11, Top: 0.11, Right: 0.41, Bottom: 0.41, Score: 0.95, Name: "face"},
		// Same box as high-score face, different class — must NOT be suppressed.
		{Left: 0.11, Top: 0.11, Right: 0.41, Bottom: 0.41, Score: 0.8, Name: "person"},
		// Disjoint face — must be kept.
		{Left: 0.6, Top: 0.6, Right: 0.9, Bottom: 0.9, Score: 0.85, Name: "face"},
	}

	got := nms(regions, 0.3)
	require.Len(t, got, 3)
	assert.Equal(t, 0.95, got[0].Score)
	assert.Equal(t, "face", got[0].Name)
	assert.Equal(t, 0.85, got[1].Score)
	assert.Equal(t, "face", got[1].Name)
	assert.Equal(t, 0.8, got[2].Score)
	assert.Equal(t, "person", got[2].Name)

	// Non-positive threshold sorts without suppressing.
	allSorted := nms(regions, 0)
	require.Len(t, allSorted, 4)
	assert.Equal(t, 0.95, allSorted[0].Score)
	assert.Equal(t, 0.7, allSorted[3].Score)
}

func TestPreprocessHelpers(t *testing.T) {
	t.Run("pixelsToNCHW BGR with zero padding and RGBA", func(t *testing.T) {
		// 2x1 RGBA: pixel0=(10,20,30,255), pixel1=(40,50,60,128)
		src := []byte{10, 20, 30, 255, 40, 50, 60, 128}
		// Pad to 4x2
		out := pixelsToNCHW(src, 2, 1, 4, 4, 2, true, 1.0)
		require.Len(t, out, 3*4*2)
		plane := 4 * 2
		// Channel 0 = B
		assert.Equal(t, float32(30), out[0])
		assert.Equal(t, float32(60), out[1])
		assert.Equal(t, float32(0), out[2]) // padded right
		assert.Equal(t, float32(0), out[4]) // padded bottom
		// Channel 1 = G
		assert.Equal(t, float32(20), out[plane+0])
		assert.Equal(t, float32(50), out[plane+1])
		// Channel 2 = R
		assert.Equal(t, float32(10), out[2*plane+0])
		assert.Equal(t, float32(40), out[2*plane+1])
	})

	t.Run("pixelsToNCHW RGB normalized", func(t *testing.T) {
		src := []byte{255, 0, 128}
		out := pixelsToNCHW(src, 1, 1, 3, 1, 1, false, 1.0/255.0)
		require.Len(t, out, 3)
		assert.InDelta(t, 1.0, out[0], 1e-6)
		assert.InDelta(t, 0.0, out[1], 1e-6)
		assert.InDelta(t, 128.0/255.0, out[2], 1e-6)
	})

	t.Run("resizeBilinearRGB preserves uniform color", func(t *testing.T) {
		src := make([]byte, 4*4*4)
		for i := range 16 {
			src[i*4+0] = 100
			src[i*4+1] = 150
			src[i*4+2] = 200
			src[i*4+3] = 255
		}
		dst := resizeBilinearRGB(src, 4, 4, 4, 2, 2)
		require.Len(t, dst, 2*2*3)
		for i := range 4 {
			assert.Equal(t, byte(100), dst[i*3+0])
			assert.Equal(t, byte(150), dst[i*3+1])
			assert.Equal(t, byte(200), dst[i*3+2])
		}
	})
}
