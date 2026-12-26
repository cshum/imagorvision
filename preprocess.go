package imagorvision

import "math"

type letterboxSpec struct {
	padVal   byte
	centered bool
	bgr      bool
	scale    float32
}

func fillFloat32(s []float32, v float32) {
	for i := range s {
		s[i] = v
	}
}

// fillNCHWPadding fills only the padding border strips around the active
// [padLeft, padLeft+scaledW) x [padTop, padTop+scaledH) content rectangle.
func fillNCHWPadding(out []float32, canvasW, canvasH, padLeft, padTop, scaledW, scaledH int, fill float32) {
	if fill == 0 || (scaledW == canvasW && scaledH == canvasH) {
		return
	}
	plane := canvasW * canvasH
	bottomStart := (padTop + scaledH) * canvasW
	rightStart := padLeft + scaledW
	hasLeft := padLeft > 0
	hasRight := rightStart < canvasW

	for c := range 3 {
		p := out[c*plane : (c+1)*plane]
		if padTop > 0 {
			fillFloat32(p[:padTop*canvasW], fill)
		}
		if bottomStart < plane {
			fillFloat32(p[bottomStart:], fill)
		}
		if hasLeft || hasRight {
			for y := padTop; y < padTop+scaledH; y++ {
				row := p[y*canvasW : (y+1)*canvasW]
				if hasLeft {
					fillFloat32(row[:padLeft], fill)
				}
				if hasRight {
					fillFloat32(row[rightStart:], fill)
				}
			}
		}
	}
}

// writeResizedNCHW fuses bilinear resize (half-pixel center aligned), RGB/BGR
// channel ordering, scaling, and NCHW layout directly into out at (padLeft, padTop).
func writeResizedNCHW(
	out []float32,
	canvasW, canvasH, padLeft, padTop, scaledW, scaledH int,
	src []byte, srcW, srcH, bands int,
	bgr bool, scale float32,
) {
	plane := canvasW * canvasH
	p0 := out[:plane]
	p1 := out[plane : 2*plane]
	p2 := out[2*plane : 3*plane]

	c0, c1, c2 := 0, 1, 2
	if bgr {
		c0, c1, c2 = 2, 1, 0
	}

	if scaledW == srcW && scaledH == srcH {
		srcStride := srcW * bands
		for y := range srcH {
			srcRow := src[y*srcStride:]
			dstOff := (y+padTop)*canvasW + padLeft
			r0 := p0[dstOff : dstOff+srcW]
			r1 := p1[dstOff : dstOff+srcW]
			r2 := p2[dstOff : dstOff+srcW]
			for x, si := 0, 0; x < srcW; x, si = x+1, si+bands {
				r0[x] = float32(srcRow[si+c0]) * scale
				r1[x] = float32(srcRow[si+c1]) * scale
				r2[x] = float32(srcRow[si+c2]) * scale
			}
		}
		return
	}

	x0Off := make([]int, scaledW)
	x1Off := make([]int, scaledW)
	wx1 := make([]float32, scaledW)
	scaleX := float64(srcW) / float64(scaledW)
	scaleY := float64(srcH) / float64(scaledH)
	maxX := srcW - 1
	maxY := srcH - 1

	for dx := range scaledW {
		sx := (float64(dx)+0.5)*scaleX - 0.5
		if sx < 0 {
			sx = 0
		}
		x0 := int(sx)
		x1 := x0 + 1
		if x0 >= maxX {
			x0 = maxX
			x1 = maxX
		} else {
			wx1[dx] = float32(sx - float64(x0))
		}
		x0Off[dx] = x0 * bands
		x1Off[dx] = x1 * bands
	}

	srcStride := srcW * bands
	for dy := range scaledH {
		sy := (float64(dy)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		}
		y0 := int(sy)
		y1 := y0 + 1
		var wy float32
		if y0 >= maxY {
			y0 = maxY
			y1 = maxY
		} else {
			wy = float32(sy - float64(y0))
		}
		wy0 := (1 - wy) * scale
		wy1 := wy * scale

		row0 := src[y0*srcStride:]
		row1 := src[y1*srcStride:]
		dstOff := (dy+padTop)*canvasW + padLeft
		r0 := p0[dstOff : dstOff+scaledW]
		r1 := p1[dstOff : dstOff+scaledW]
		r2 := p2[dstOff : dstOff+scaledW]

		for dx := range scaledW {
			wx := wx1[dx]
			wx0 := 1 - wx
			w00 := wy0 * wx0
			w01 := wy0 * wx
			w10 := wy1 * wx0
			w11 := wy1 * wx

			i0 := x0Off[dx]
			i1 := x1Off[dx]

			r0[dx] = float32(row0[i0+c0])*w00 + float32(row0[i1+c0])*w01 +
				float32(row1[i0+c0])*w10 + float32(row1[i1+c0])*w11
			r1[dx] = float32(row0[i0+c1])*w00 + float32(row0[i1+c1])*w01 +
				float32(row1[i0+c1])*w10 + float32(row1[i1+c1])*w11
			r2[dx] = float32(row0[i0+c2])*w00 + float32(row0[i1+c2])*w01 +
				float32(row1[i0+c2])*w10 + float32(row1[i1+c2])*w11
		}
	}
}

// letterboxToNCHW resizes row-major sRGB(A) pixels preserving aspect ratio to
// fit within (dstW, dstH), fills padding strips according to spec, and writes
// an NCHW float32 tensor of shape [1, 3, dstH, dstW].
func letterboxToNCHW(src []byte, srcW, srcH, bands, dstW, dstH int, spec letterboxSpec) ([]float32, PreprocessMeta) {
	r := math.Min(float64(dstW)/float64(srcW), float64(dstH)/float64(srcH))
	scaledW := max(1, min(dstW, int(math.Round(float64(srcW)*r))))
	scaledH := max(1, min(dstH, int(math.Round(float64(srcH)*r))))

	padLeft, padTop := 0, 0
	if spec.centered {
		padLeft = (dstW - scaledW) / 2
		padTop = (dstH - scaledH) / 2
	}

	out := make([]float32, 3*dstW*dstH)
	fillNCHWPadding(out, dstW, dstH, padLeft, padTop, scaledW, scaledH, float32(spec.padVal)*spec.scale)
	writeResizedNCHW(out, dstW, dstH, padLeft, padTop, scaledW, scaledH, src, srcW, srcH, bands, spec.bgr, spec.scale)

	meta := PreprocessMeta{
		SrcWidth:    srcW,
		SrcHeight:   srcH,
		InputWidth:  dstW,
		InputHeight: dstH,
		ScaleX:      float64(scaledW) / float64(srcW),
		ScaleY:      float64(scaledH) / float64(srcH),
		PadLeft:     float64(padLeft),
		PadTop:      float64(padTop),
	}
	return out, meta
}
