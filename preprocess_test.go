package imagorvision

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPreprocessHelpers(t *testing.T) {
	t.Run("writeResizedNCHW 1:1 fast path BGR with zero padding and RGBA", func(t *testing.T) {
		src := []byte{10, 20, 30, 255, 40, 50, 60, 128}
		out := make([]float32, 3*4*2)
		writeResizedNCHW(out, 4, 2, 0, 0, 2, 1, src, 2, 1, 4, true, 1.0)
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

	t.Run("writeResizedNCHW 1:1 RGB normalized", func(t *testing.T) {
		src := []byte{255, 0, 128}
		out := make([]float32, 3)
		writeResizedNCHW(out, 1, 1, 0, 0, 1, 1, src, 1, 1, 3, false, 1.0/255.0)
		assert.InDelta(t, 1.0, out[0], 1e-6)
		assert.InDelta(t, 0.0, out[1], 1e-6)
		assert.InDelta(t, 128.0/255.0, out[2], 1e-6)
	})

	t.Run("writeResizedNCHW fused bilinear resize preserves uniform color", func(t *testing.T) {
		src := make([]byte, 4*4*4)
		for i := range 16 {
			src[i*4+0] = 100
			src[i*4+1] = 150
			src[i*4+2] = 200
			src[i*4+3] = 255
		}
		out := make([]float32, 3*2*2)
		writeResizedNCHW(out, 2, 2, 0, 0, 2, 2, src, 4, 4, 4, false, 1.0)
		plane := 4
		for i := range 4 {
			assert.InDelta(t, 100.0, out[i], 1e-4)
			assert.InDelta(t, 150.0, out[plane+i], 1e-4)
			assert.InDelta(t, 200.0, out[2*plane+i], 1e-4)
		}
	})

	t.Run("pixelBufferLen and tensorBufferLen reject invalid and overflowing dimensions", func(t *testing.T) {
		n, ok := pixelBufferLen(10, 20, 3)
		assert.True(t, ok)
		assert.Equal(t, 600, n)

		_, ok = pixelBufferLen(0, 20, 3)
		assert.False(t, ok)
		_, ok = pixelBufferLen(10, 20, 2)
		assert.False(t, ok)
		_, ok = pixelBufferLen(math.MaxInt, 2, 3)
		assert.False(t, ok)

		tn, ok := tensorBufferLen(640, 640)
		assert.True(t, ok)
		assert.Equal(t, 3*640*640, tn)
		_, ok = tensorBufferLen(math.MaxInt/3, 1)
		assert.False(t, ok)
	})

	t.Run("letterboxToNCHW centered RGB normalized", func(t *testing.T) {
		// 8x4 landscape RGBA image filled with (255, 128, 0, 200) -> fits into 4x4 as 4x2 centered (padTop=1).
		src := make([]byte, 8*4*4)
		for i := 0; i < len(src); i += 4 {
			src[i+0] = 255
			src[i+1] = 128
			src[i+2] = 0
			src[i+3] = 200
		}
		out, meta := letterboxToNCHW(src, 8, 4, 4, 4, 4, yoloLetterbox)
		require.Len(t, out, 3*4*4)
		assert.Equal(t, PreprocessMeta{
			SrcWidth:    8,
			SrcHeight:   4,
			InputWidth:  4,
			InputHeight: 4,
			ScaleX:      0.5,
			ScaleY:      0.5,
			PadLeft:     0,
			PadTop:      1,
		}, meta)

		plane := 16
		pad := float32(114) / 255.0
		// Row 0 and row 3 are letterbox padding.
		for x := range 4 {
			for _, y := range []int{0, 3} {
				di := y*4 + x
				assert.InDelta(t, pad, out[di], 1e-6)
				assert.InDelta(t, pad, out[plane+di], 1e-6)
				assert.InDelta(t, pad, out[2*plane+di], 1e-6)
			}
		}
		// Rows 1..2 are resized RGB normalized to [0, 1].
		for x := range 4 {
			for _, y := range []int{1, 2} {
				di := y*4 + x
				assert.InDelta(t, 1.0, out[di], 1e-6)
				assert.InDelta(t, 128.0/255.0, out[plane+di], 1e-6)
				assert.InDelta(t, 0.0, out[2*plane+di], 1e-6)
			}
		}
	})

	t.Run("letterboxToNCHW centered portrait fills left and right strips", func(t *testing.T) {
		// 4x8 portrait RGB image filled with (50, 100, 150) -> fits into 4x4 as 2x4 centered (padLeft=1).
		src := make([]byte, 4*8*3)
		for i := 0; i < len(src); i += 3 {
			src[i+0] = 50
			src[i+1] = 100
			src[i+2] = 150
		}
		out, meta := letterboxToNCHW(src, 4, 8, 3, 4, 4, yoloLetterbox)
		require.Len(t, out, 3*4*4)
		assert.Equal(t, 1.0, meta.PadLeft)
		assert.Equal(t, 0.0, meta.PadTop)

		plane := 16
		pad := float32(114) / 255.0
		for y := range 4 {
			for _, x := range []int{0, 3} {
				di := y*4 + x
				assert.InDelta(t, pad, out[di], 1e-6)
				assert.InDelta(t, pad, out[plane+di], 1e-6)
				assert.InDelta(t, pad, out[2*plane+di], 1e-6)
			}
			for _, x := range []int{1, 2} {
				di := y*4 + x
				assert.InDelta(t, 50.0/255.0, out[di], 1e-5)
				assert.InDelta(t, 100.0/255.0, out[plane+di], 1e-5)
				assert.InDelta(t, 150.0/255.0, out[2*plane+di], 1e-5)
			}
		}
	})

	t.Run("letterboxToNCHW top-left BGR 0..255", func(t *testing.T) {
		// 2x4 portrait RGB image filled with (10, 20, 30) -> fits into 4x4 as 2x4 at top-left (padLeft=0, padTop=0).
		src := make([]byte, 2*4*3)
		for i := 0; i < len(src); i += 3 {
			src[i+0] = 10
			src[i+1] = 20
			src[i+2] = 30
		}
		out, meta := letterboxToNCHW(src, 2, 4, 3, 4, 4, yoloxLetterbox)
		require.Len(t, out, 3*4*4)
		assert.Equal(t, PreprocessMeta{
			SrcWidth:    2,
			SrcHeight:   4,
			InputWidth:  4,
			InputHeight: 4,
			ScaleX:      1.0,
			ScaleY:      1.0,
			PadLeft:     0,
			PadTop:      0,
		}, meta)

		plane := 16
		for y := range 4 {
			// Columns 0..1 hold BGR content (30, 20, 10).
			for x := range 2 {
				di := y*4 + x
				assert.Equal(t, float32(30), out[di])
				assert.Equal(t, float32(20), out[plane+di])
				assert.Equal(t, float32(10), out[2*plane+di])
			}
			// Columns 2..3 hold pad value 114 across all channels.
			for x := 2; x < 4; x++ {
				di := y*4 + x
				assert.Equal(t, float32(114), out[di])
				assert.Equal(t, float32(114), out[plane+di])
				assert.Equal(t, float32(114), out[2*plane+di])
			}
		}
	})
}

func TestPreprocessPresetAndResizeNormalized(t *testing.T) {
	t.Run("preset string and parsing", func(t *testing.T) {
		assert.Equal(t, "imagenet", PreprocessImageNet.String())
		assert.Equal(t, "clip", PreprocessCLIP.String())
		assert.Equal(t, "siglip", PreprocessSigLIP.String())
		assert.Equal(t, "raw", PreprocessRaw.String())
		assert.Equal(t, "preprocess(99)", PreprocessPreset(99).String())

		for _, tc := range []struct {
			raw  string
			want PreprocessPreset
		}{
			{raw: "", want: PreprocessCLIP},
			{raw: "imagenet", want: PreprocessImageNet},
			{raw: " CLIP ", want: PreprocessCLIP},
			{raw: "SigLIP", want: PreprocessSigLIP},
			{raw: "raw", want: PreprocessRaw},
		} {
			got, err := parsePreprocessPreset("-vision-embed-preprocess", tc.raw, PreprocessCLIP)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		}

		_, err := parsePreprocessPreset("-vision-embed-preprocess", "unknown", PreprocessImageNet)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "-vision-embed-preprocess")
		assert.Contains(t, err.Error(), "unknown")
	})

	t.Run("all presets 1:1 fast path exact normalization and RGBA alpha ignored", func(t *testing.T) {
		// 1x1 RGBA pixel (255, 128, 0, 42)
		src := []byte{255, 128, 0, 42}
		presets := []struct {
			preset PreprocessPreset
			mean   [3]float64
			std    [3]float64
		}{
			{PreprocessImageNet, [3]float64{0.485, 0.456, 0.406}, [3]float64{0.229, 0.224, 0.225}},
			{PreprocessCLIP, [3]float64{0.48145466, 0.4578275, 0.40821073}, [3]float64{0.26862954, 0.26130258, 0.27577711}},
			{PreprocessSigLIP, [3]float64{0.5, 0.5, 0.5}, [3]float64{0.5, 0.5, 0.5}},
			{PreprocessRaw, [3]float64{0, 0, 0}, [3]float64{1, 1, 1}},
		}
		for _, tc := range presets {
			t.Run(tc.preset.String(), func(t *testing.T) {
				out := resizeNormalizedNCHW(src, 1, 1, 4, 1, 1, tc.preset.spec())
				require.Len(t, out, 3)
				rgb := [3]float64{255.0 / 255.0, 128.0 / 255.0, 0.0 / 255.0}
				for c := range 3 {
					want := (rgb[c] - tc.mean[c]) / tc.std[c]
					assert.InDelta(t, want, float64(out[c]), 1e-5)
				}
			})
		}
	})

	t.Run("center crop drops outer bands on landscape image", func(t *testing.T) {
		// 8x4 RGB: columns 0..1 and 6..7 are red (255,0,0); middle 4x4 (columns 2..5) is green (0,255,0).
		src := make([]byte, 8*4*3)
		for y := range 4 {
			for x := range 8 {
				i := (y*8 + x) * 3
				if x >= 2 && x <= 5 {
					src[i+1] = 255
				} else {
					src[i+0] = 255
				}
			}
		}
		// Center-crop spec with Raw normalization: 2x2 output should see ONLY green (0, 1, 0).
		spec := preprocessSpec{centerCrop: true, mean: [3]float32{0, 0, 0}, std: [3]float32{1, 1, 1}}
		out := resizeNormalizedNCHW(src, 8, 4, 3, 2, 2, spec)
		require.Len(t, out, 3*4)
		for i := range 4 {
			assert.InDelta(t, 0.0, float64(out[i]), 1e-5)
			assert.InDelta(t, 1.0, float64(out[4+i]), 1e-5)
			assert.InDelta(t, 0.0, float64(out[8+i]), 1e-5)
		}
	})

	t.Run("center crop drops top and bottom bands on portrait image", func(t *testing.T) {
		// 4x8 RGB: rows 0..1 and 6..7 are red; middle 4x4 (rows 2..5) is blue (0,0,255).
		src := make([]byte, 4*8*3)
		for y := range 8 {
			for x := range 4 {
				i := (y*4 + x) * 3
				if y >= 2 && y <= 5 {
					src[i+2] = 255
				} else {
					src[i+0] = 255
				}
			}
		}
		spec := preprocessSpec{centerCrop: true, mean: [3]float32{0, 0, 0}, std: [3]float32{1, 1, 1}}
		out := resizeNormalizedNCHW(src, 4, 8, 3, 2, 2, spec)
		require.Len(t, out, 3*4)
		for i := range 4 {
			assert.InDelta(t, 0.0, float64(out[i]), 1e-5)
			assert.InDelta(t, 0.0, float64(out[4+i]), 1e-5)
			assert.InDelta(t, 1.0, float64(out[8+i]), 1e-5)
		}
	})

	t.Run("stretch resize keeps outer bands across full width", func(t *testing.T) {
		// 4x2 RGBA: left half (x=0,1) is red (255,0,0), right half (x=2,3) is blue (0,0,255).
		src := make([]byte, 4*2*4)
		for y := range 2 {
			for x := range 4 {
				i := (y*4 + x) * 4
				if x < 2 {
					src[i+0] = 255
				} else {
					src[i+2] = 255
				}
				src[i+3] = 123
			}
		}
		// Stretch to 2x2 with SigLIP ([-1, 1]): left col is (+1, -1, -1), right col is (-1, -1, +1).
		out := resizeNormalizedNCHW(src, 4, 2, 4, 2, 2, PreprocessSigLIP.spec())
		require.Len(t, out, 3*4)
		for y := range 2 {
			left := y * 2
			right := y*2 + 1
			assert.InDelta(t, 1.0, float64(out[left]), 1e-5)
			assert.InDelta(t, -1.0, float64(out[4+left]), 1e-5)
			assert.InDelta(t, -1.0, float64(out[8+left]), 1e-5)

			assert.InDelta(t, -1.0, float64(out[right]), 1e-5)
			assert.InDelta(t, -1.0, float64(out[4+right]), 1e-5)
			assert.InDelta(t, 1.0, float64(out[8+right]), 1e-5)
		}
	})

	t.Run("upscaling 2x2 to 4x4 in stretch and center-crop modes", func(t *testing.T) {
		// 2x2 RGB: left column is black (0,0,0), right column is white (255,255,255).
		src := []byte{
			0, 0, 0, 255, 255, 255,
			0, 0, 0, 255, 255, 255,
		}
		for _, centerCrop := range []bool{false, true} {
			spec := preprocessSpec{centerCrop: centerCrop, mean: [3]float32{0, 0, 0}, std: [3]float32{1, 1, 1}}
			out := resizeNormalizedNCHW(src, 2, 2, 3, 4, 4, spec)
			require.Len(t, out, 3*16)
			// Half-pixel aligned bilinear coordinates for 2 -> 4: sx = [-0.25 (clamped 0), 0.25, 0.75, 1.25 (clamped 1)].
			wantCols := [4]float64{0.0, 0.25, 0.75, 1.0}
			for c := range 3 {
				for y := range 4 {
					for x := range 4 {
						assert.InDelta(t, wantCols[x], float64(out[c*16+y*4+x]), 1e-5)
					}
				}
			}
		}
	})
}
