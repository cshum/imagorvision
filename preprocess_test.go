package imagoronnx

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPreprocessHelpers(t *testing.T) {
	t.Run("pixelsToNCHW BGR with zero padding and RGBA", func(t *testing.T) {
		src := []byte{10, 20, 30, 255, 40, 50, 60, 128}
		out := pixelsToNCHW(src, 2, 1, 4, 4, 2, true, 1.0)
		require.Len(t, out, 3*4*2)
		plane := 4 * 2
		assert.Equal(t, float32(30), out[0])
		assert.Equal(t, float32(60), out[1])
		assert.Equal(t, float32(0), out[2])
		assert.Equal(t, float32(0), out[4])
		assert.Equal(t, float32(20), out[plane+0])
		assert.Equal(t, float32(50), out[plane+1])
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

	t.Run("pixelBufferLen rejects invalid and overflowing dimensions", func(t *testing.T) {
		n, ok := pixelBufferLen(10, 20, 3)
		assert.True(t, ok)
		assert.Equal(t, 600, n)

		_, ok = pixelBufferLen(0, 20, 3)
		assert.False(t, ok)
		_, ok = pixelBufferLen(10, 20, 2)
		assert.False(t, ok)
		_, ok = pixelBufferLen(math.MaxInt, 2, 3)
		assert.False(t, ok)
	})
}
