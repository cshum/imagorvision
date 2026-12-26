package imagorvision

import (
	"fmt"
	"math"
)

// PreprocessPreset selects the image resize and RGB normalization convention
// applied before running an embedding or classification model.
type PreprocessPreset int

const (
	// PreprocessImageNet applies center-crop resize and ImageNet RGB normalization.
	PreprocessImageNet PreprocessPreset = iota
	// PreprocessCLIP applies center-crop resize and OpenAI CLIP RGB normalization.
	PreprocessCLIP
	// PreprocessSigLIP applies stretch resize and [-1, 1] RGB normalization.
	PreprocessSigLIP
	// PreprocessRaw applies stretch resize and [0, 1] RGB scaling without mean subtraction.
	PreprocessRaw
)

type preprocessSpec struct {
	name       string
	centerCrop bool
	mean       [3]float32
	std        [3]float32
}

var preprocessSpecs = [...]preprocessSpec{
	PreprocessImageNet: {
		name:       "imagenet",
		centerCrop: true,
		mean:       [3]float32{0.485, 0.456, 0.406},
		std:        [3]float32{0.229, 0.224, 0.225},
	},
	PreprocessCLIP: {
		name:       "clip",
		centerCrop: true,
		mean:       [3]float32{0.48145466, 0.4578275, 0.40821073},
		std:        [3]float32{0.26862954, 0.26130258, 0.27577711},
	},
	PreprocessSigLIP: {
		name:       "siglip",
		centerCrop: false,
		mean:       [3]float32{0.5, 0.5, 0.5},
		std:        [3]float32{0.5, 0.5, 0.5},
	},
	PreprocessRaw: {
		name:       "raw",
		centerCrop: false,
		mean:       [3]float32{0, 0, 0},
		std:        [3]float32{1, 1, 1},
	},
}

func preprocessPresetNames() []string {
	names := make([]string, len(preprocessSpecs))
	for i, spec := range preprocessSpecs {
		names[i] = spec.name
	}
	return names
}

// String returns the canonical lowercase name of the preprocessing preset.
func (p PreprocessPreset) String() string {
	if int(p) >= 0 && int(p) < len(preprocessSpecs) {
		return preprocessSpecs[p].name
	}
	return fmt.Sprintf("preprocess(%d)", int(p))
}

func (p PreprocessPreset) spec() preprocessSpec {
	if int(p) >= 0 && int(p) < len(preprocessSpecs) {
		return preprocessSpecs[p]
	}
	return preprocessSpecs[PreprocessImageNet]
}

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

// resampleToNCHW fuses half-pixel center-aligned bilinear resampling, RGB/BGR
// channel ordering, per-channel affine normalization (v*scale[c] + bias[c]),
// and NCHW layout directly into out at (padLeft, padTop).
func resampleToNCHW(
	out []float32,
	canvasW, canvasH, padLeft, padTop, scaledW, scaledH int,
	src []byte, srcW, srcH, bands int,
	originX, originY, stepX, stepY float64,
	bgr bool, scale, bias [3]float32,
) {
	plane := canvasW * canvasH
	p0 := out[:plane]
	p1 := out[plane : 2*plane]
	p2 := out[2*plane : 3*plane]

	c0, c1, c2 := 0, 1, 2
	if bgr {
		c0, c1, c2 = 2, 1, 0
	}
	s0, s1, s2 := scale[0], scale[1], scale[2]
	b0, b1, b2 := bias[0], bias[1], bias[2]

	srcStride := srcW * bands
	if scaledW == srcW && scaledH == srcH && originX == 0 && originY == 0 && stepX == 1 && stepY == 1 {
		for y := range srcH {
			srcRow := src[y*srcStride:]
			dstOff := (y+padTop)*canvasW + padLeft
			r0 := p0[dstOff : dstOff+srcW]
			r1 := p1[dstOff : dstOff+srcW]
			r2 := p2[dstOff : dstOff+srcW]
			for x, si := 0, 0; x < srcW; x, si = x+1, si+bands {
				r0[x] = float32(srcRow[si+c0])*s0 + b0
				r1[x] = float32(srcRow[si+c1])*s1 + b1
				r2[x] = float32(srcRow[si+c2])*s2 + b2
			}
		}
		return
	}

	x0Off := make([]int, scaledW)
	x1Off := make([]int, scaledW)
	wx1 := make([]float32, scaledW)
	maxX := srcW - 1
	maxY := srcH - 1

	for dx := range scaledW {
		sx := originX + (float64(dx)+0.5)*stepX - 0.5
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

	for dy := range scaledH {
		sy := originY + (float64(dy)+0.5)*stepY - 0.5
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
		wy0 := 1 - wy
		wy1 := wy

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

			v0 := float32(row0[i0+c0])*w00 + float32(row0[i1+c0])*w01 +
				float32(row1[i0+c0])*w10 + float32(row1[i1+c0])*w11
			v1 := float32(row0[i0+c1])*w00 + float32(row0[i1+c1])*w01 +
				float32(row1[i0+c1])*w10 + float32(row1[i1+c1])*w11
			v2 := float32(row0[i0+c2])*w00 + float32(row0[i1+c2])*w01 +
				float32(row1[i0+c2])*w10 + float32(row1[i1+c2])*w11

			r0[dx] = v0*s0 + b0
			r1[dx] = v1*s1 + b1
			r2[dx] = v2*s2 + b2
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
	resampleToNCHW(
		out,
		canvasW, canvasH, padLeft, padTop, scaledW, scaledH,
		src, srcW, srcH, bands,
		0, 0, float64(srcW)/float64(scaledW), float64(srcH)/float64(scaledH),
		bgr, [3]float32{scale, scale, scale}, [3]float32{},
	)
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

// resizeNormalizedNCHW fuses optional center-crop or stretch resize (half-pixel
// center-aligned bilinear interpolation), per-channel RGB normalization
// (v/255 - mean[c]) / std[c], and NCHW [1, 3, dstH, dstW] layout in one pass.
func resizeNormalizedNCHW(src []byte, srcW, srcH, bands, dstW, dstH int, spec preprocessSpec) []float32 {
	out := make([]float32, 3*dstW*dstH)

	var originX, originY, stepX, stepY float64
	if spec.centerCrop {
		coverScale := math.Max(float64(dstW)/float64(srcW), float64(dstH)/float64(srcH))
		step := 1.0 / coverScale
		stepX = step
		stepY = step
		originX = (float64(srcW) - float64(dstW)*step) * 0.5
		originY = (float64(srcH) - float64(dstH)*step) * 0.5
	} else {
		stepX = float64(srcW) / float64(dstW)
		stepY = float64(srcH) / float64(dstH)
	}

	scale := [3]float32{
		float32(1.0 / (255.0 * float64(spec.std[0]))),
		float32(1.0 / (255.0 * float64(spec.std[1]))),
		float32(1.0 / (255.0 * float64(spec.std[2]))),
	}
	bias := [3]float32{
		float32(-float64(spec.mean[0]) / float64(spec.std[0])),
		float32(-float64(spec.mean[1]) / float64(spec.std[1])),
		float32(-float64(spec.mean[2]) / float64(spec.std[2])),
	}

	resampleToNCHW(
		out,
		dstW, dstH, 0, 0, dstW, dstH,
		src, srcW, srcH, bands,
		originX, originY, stepX, stepY,
		false, scale, bias,
	)
	return out
}
