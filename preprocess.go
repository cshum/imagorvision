package imagoronnx

import "math"

// resizeBilinearRGB resizes a row-major sRGB(A) pixel buffer into a tightly
// packed 3-channel RGB buffer of size dstW * dstH * 3 using bilinear
// interpolation with half-pixel center alignment.
func resizeBilinearRGB(src []byte, srcW, srcH, bands, dstW, dstH int) []byte {
	dst := make([]byte, dstW*dstH*3)
	scaleX := float64(srcW) / float64(dstW)
	scaleY := float64(srcH) / float64(dstH)

	for dy := range dstH {
		sy := (float64(dy)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(math.Floor(sy))
		y1 := y0 + 1
		if y0 >= srcH-1 {
			y0 = srcH - 1
			y1 = srcH - 1
		}
		wy := sy - float64(y0)
		wy0 := 1.0 - wy

		row0 := y0 * srcW * bands
		row1 := y1 * srcW * bands
		dstRow := dy * dstW * 3

		for dx := range dstW {
			sx := (float64(dx)+0.5)*scaleX - 0.5
			if sx < 0 {
				sx = 0
			}
			x0 := int(math.Floor(sx))
			x1 := x0 + 1
			if x0 >= srcW-1 {
				x0 = srcW - 1
				x1 = srcW - 1
			}
			wx := sx - float64(x0)
			wx0 := 1.0 - wx

			w00 := wy0 * wx0
			w01 := wy0 * wx
			w10 := wy * wx0
			w11 := wy * wx

			i00 := row0 + x0*bands
			i01 := row0 + x1*bands
			i10 := row1 + x0*bands
			i11 := row1 + x1*bands
			di := dstRow + dx*3

			for c := range 3 {
				v := float64(src[i00+c])*w00 +
					float64(src[i01+c])*w01 +
					float64(src[i10+c])*w10 +
					float64(src[i11+c])*w11
				dst[di+c] = byte(math.Round(v))
			}
		}
	}
	return dst
}

// pixelsToNCHW converts row-major sRGB(A) pixels of size (srcW, srcH) into a
// zero-padded NCHW float32 buffer of shape [1, 3, dstH, dstW], placed at the
// top-left corner. If bgr is true, channels are written in B, G, R order;
// otherwise R, G, B. Each pixel value is multiplied by scale (e.g. 1.0 for
// [0, 255] or 1/255.0 for [0, 1]).
func pixelsToNCHW(src []byte, srcW, srcH, bands, dstW, dstH int, bgr bool, scale float32) []float32 {
	plane := dstW * dstH
	out := make([]float32, 3*plane)

	c0, c1, c2 := 0, 1, 2
	if bgr {
		c0, c1, c2 = 2, 1, 0
	}

	for y := range srcH {
		srcRow := y * srcW * bands
		dstRow := y * dstW
		for x := range srcW {
			si := srcRow + x*bands
			di := dstRow + x
			out[di] = float32(src[si+c0]) * scale
			out[plane+di] = float32(src[si+c1]) * scale
			out[2*plane+di] = float32(src[si+c2]) * scale
		}
	}
	return out
}
