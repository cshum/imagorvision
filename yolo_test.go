package imagorvision

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// testLetterboxMeta returns PreprocessMeta for a 1000x500 image centered inside
// a 640x640 canvas (scaled 640x320, padLeft=0, padTop=160, scale=0.64).
func testLetterboxMeta() PreprocessMeta {
	return PreprocessMeta{
		SrcWidth:    1000,
		SrcHeight:   500,
		InputWidth:  640,
		InputHeight: 640,
		ScaleX:      0.64,
		ScaleY:      0.64,
		PadLeft:     0,
		PadTop:      160,
	}
}

func assertRegionBox(t *testing.T, r imagor.DetectorRegion, name string, score, left, top, right, bottom float64) {
	t.Helper()
	assert.Equal(t, name, r.Name)
	assert.InDelta(t, score, r.Score, 1e-4)
	assert.InDelta(t, left, r.Left, 1e-5)
	assert.InDelta(t, top, r.Top, 1e-5)
	assert.InDelta(t, right, r.Right, 1e-5)
	assert.InDelta(t, bottom, r.Bottom, 1e-5)
}

func TestYOLOTypeString(t *testing.T) {
	assert.Equal(t, "auto", YOLOAuto.String())
	assert.Equal(t, "yolov8", YOLOv8.String())
	assert.Equal(t, "yolox", YOLOX.String())
	assert.Equal(t, "yolov5", YOLOv5.String())
	assert.Equal(t, "yolov10", YOLOv10.String())
	assert.Equal(t, "yolo(99)", YOLOType(99).String())
}

func TestYOLOConfigure(t *testing.T) {
	t.Run("auto-detects YOLO variants from output tensor shapes", func(t *testing.T) {
		cases := []struct {
			name        string
			inputShape  []int64
			outputName  string
			outputShape []int64
			labels      []string
			wantType    YOLOType
			wantSize    int
		}{
			{
				name:        "YOLOX tiny 416",
				inputShape:  []int64{1, 3, 416, 416},
				outputName:  "output",
				outputShape: []int64{1, 3549, 85},
				wantType:    YOLOX,
				wantSize:    416,
			},
			{
				name:        "YOLOX s 640",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output",
				outputShape: []int64{1, 8400, 85},
				wantType:    YOLOX,
				wantSize:    640,
			},
			{
				name:        "YOLOX 4-stride 640",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output",
				outputShape: []int64{1, 8500, 85},
				wantType:    YOLOX,
				wantSize:    640,
			},
			{
				name:        "YOLOX single-class 640 does not collide with YOLOv10",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output",
				outputShape: []int64{1, 8400, 6},
				labels:      []string{"person"},
				wantType:    YOLOX,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 / YOLO11 standard channel-first",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 84, 8400},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 custom output name predictions",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "predictions",
				outputShape: []int64{1, 84, 8400},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 single-class channel-first",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 5, 8400},
				labels:      []string{"face"},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 single-class transposed proposal-first",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 8400, 5},
				labels:      []string{"face"},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 single-class transposed dynamic N",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, -1, 5},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 transposed proposal-first",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 8400, 84},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 square shape [1, 84, 84]",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 84, 84},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv8 2-class square shape [1, 6, 6] respects labels",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 6, 6},
				labels:      []string{"cat", "dog"},
				wantType:    YOLOv8,
				wantSize:    640,
			},
			{
				name:        "YOLOv5 640",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 25200, 85},
				wantType:    YOLOv5,
				wantSize:    640,
			},
			{
				name:        "YOLOv5 416",
				inputShape:  []int64{1, 3, 416, 416},
				outputName:  "output0",
				outputShape: []int64{1, 10647, 85},
				wantType:    YOLOv5,
				wantSize:    416,
			},
			{
				name:        "YOLOv10 static top-K",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 300, 6},
				wantType:    YOLOv10,
				wantSize:    640,
			},
			{
				name:        "YOLOv10 dynamic N",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, -1, 6},
				wantType:    YOLOv10,
				wantSize:    640,
			},
			{
				name:        "YOLOv10 small N [1, 3, 6]",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 3, 6},
				wantType:    YOLOv10,
				wantSize:    640,
			},
			{
				name:        "YOLOv10 empty [1, 0, 6]",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 0, 6},
				wantType:    YOLOv10,
				wantSize:    640,
			},
			{
				name:        "YOLOv10 square [1, 6, 6] with COCO labels",
				inputShape:  []int64{1, 3, 640, 640},
				outputName:  "output0",
				outputShape: []int64{1, 6, 6},
				wantType:    YOLOv10,
				wantSize:    640,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				var opts []YOLOOption
				if len(tc.labels) > 0 {
					opts = append(opts, WithYOLOLabels(tc.labels))
				}
				m := NewYOLOModel(opts...)
				err := m.Configure(SessionInfo{
					InputNames:   []string{"images"},
					InputShapes:  [][]int64{tc.inputShape},
					OutputNames:  []string{tc.outputName},
					OutputShapes: [][]int64{tc.outputShape},
				})
				require.NoError(t, err)
				assert.Equal(t, tc.wantType, m.resolvedType)
				assert.Equal(t, tc.wantSize, m.inputSize)
				assert.Equal(t, []string{tc.outputName}, m.OutputNames())
			})
		}
	})

	t.Run("explicit type overrides auto-detection", func(t *testing.T) {
		m := NewYOLOModel(WithYOLOType(YOLOv5))
		err := m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 84, 8400}},
		})
		require.NoError(t, err)
		assert.Equal(t, YOLOv5, m.resolvedType)
	})

	t.Run("static input shape checks and labels file", func(t *testing.T) {
		dir := t.TempDir()
		p := filepath.Join(dir, "labels.txt")
		require.NoError(t, os.WriteFile(p, []byte("alpha\nbeta\n"), 0o600))

		m := NewYOLOModel(WithYOLOInputSize(512), WithYOLOLabelsFile(p))
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"img"},
			InputShapes:  [][]int64{{1, 3, 512, 512}},
			OutputNames:  []string{"out"},
			OutputShapes: [][]int64{{1, 6, 100}},
		}))
		assert.Equal(t, []string{"alpha", "beta"}, m.labels)
		assert.Equal(t, "img", m.inputName)
		assert.Equal(t, []string{"out"}, m.OutputNames())

		mMismatch := NewYOLOModel(WithYOLOInputSize(640))
		assert.ErrorContains(t, mMismatch.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 416, 416}},
		}), "does not match model static input size")

		mNonSquare := NewYOLOModel()
		assert.ErrorContains(t, mNonSquare.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 480, 640}},
		}), "non-square")

		mBadShape := NewYOLOModel()
		assert.ErrorContains(t, mBadShape.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"out"},
			OutputShapes: [][]int64{{1, 3, 20, 20}},
		}), "unsupported output tensor shape")

		mBadBatch := NewYOLOModel()
		assert.ErrorContains(t, mBadBatch.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"out"},
			OutputShapes: [][]int64{{2, 84, 8400}},
		}), "unsupported batch size")

		mMissingLabels := NewYOLOModel(WithYOLOLabelsFile(filepath.Join(dir, "missing.txt")))
		assert.ErrorContains(t, mMissingLabels.Configure(SessionInfo{}), "open labels file")
	})

	t.Run("options ignore invalid values and allow resetting input size", func(t *testing.T) {
		m := NewYOLOModel(
			WithYOLOType(YOLOType(99)),
			WithYOLOInputSize(512),
			WithYOLOInputSize(0),
			WithYOLOScoreThreshold(math.NaN()),
			WithYOLOScoreThreshold(-0.1),
			WithYOLOScoreThreshold(1.5),
			WithYOLOIoUThreshold(math.NaN()),
			WithYOLOIoUThreshold(-0.2),
			WithYOLOIoUThreshold(2.0),
		)
		assert.Equal(t, YOLOAuto, m.yoloType)
		assert.Equal(t, 640, m.inputSize)
		assert.False(t, m.inputSizeConfigured)
		assert.Equal(t, 0.25, m.scoreThreshold)
		assert.Equal(t, 0.45, m.iouThreshold)
	})
}

func TestYOLOPrepare(t *testing.T) {
	// 8x4 image filled with RGB (20, 40, 60)
	buf := make([]byte, 8*4*3)
	for i := 0; i < len(buf); i += 3 {
		buf[i+0] = 20
		buf[i+1] = 40
		buf[i+2] = 60
	}

	t.Run("YOLOX uses top-left BGR 0..255 with 114 padding", func(t *testing.T) {
		m := NewYOLOModel(WithYOLOType(YOLOX), WithYOLOInputSize(4))
		tensors, meta, err := m.Prepare(buf, 8, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, "images", tensors[0].Name)
		assert.Equal(t, []int64{1, 3, 4, 4}, tensors[0].Shape)
		assert.Equal(t, 0.0, meta.PadLeft)
		assert.Equal(t, 0.0, meta.PadTop)
		assert.InDelta(t, 0.5, meta.ScaleX, 1e-6)
		assert.InDelta(t, 0.5, meta.ScaleY, 1e-6)

		plane := 16
		// Top-left pixel (0,0) is BGR (60, 40, 20).
		assert.Equal(t, float32(60), tensors[0].Float32[0])
		assert.Equal(t, float32(40), tensors[0].Float32[plane])
		assert.Equal(t, float32(20), tensors[0].Float32[2*plane])
		// Bottom padding row (y=3, x=0) is 114.
		assert.Equal(t, float32(114), tensors[0].Float32[3*4])
	})

	t.Run("YOLOv8 uses centered RGB 0..1 with 114/255 padding", func(t *testing.T) {
		m := NewYOLOModel(WithYOLOType(YOLOv8), WithYOLOInputSize(4))
		tensors, meta, err := m.Prepare(buf, 8, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, 0.0, meta.PadLeft)
		assert.Equal(t, 1.0, meta.PadTop)

		plane := 16
		// Row 0 is padding 114/255.
		assert.InDelta(t, 114.0/255.0, tensors[0].Float32[0], 1e-6)
		// Row 1 is RGB (20, 40, 60)/255.
		assert.InDelta(t, 20.0/255.0, tensors[0].Float32[4], 1e-6)
		assert.InDelta(t, 40.0/255.0, tensors[0].Float32[plane+4], 1e-6)
		assert.InDelta(t, 60.0/255.0, tensors[0].Float32[2*plane+4], 1e-6)
	})

	t.Run("rejects invalid pixels", func(t *testing.T) {
		m := NewYOLOModel()
		_, _, err := m.Prepare(nil, 10, 10, 3)
		assert.ErrorContains(t, err, "pixel buffer too short")
	})
}

func TestYOLODecodeYOLOX(t *testing.T) {
	// 64x64 input -> stride 8: 8x8=64, stride 16: 4x4=16, stride 32: 2x2=4 -> total 84 cells.
	// Source image: 128x64 -> ScaleX=0.5, ScaleY=0.5, PadLeft=0, PadTop=0.
	meta := PreprocessMeta{
		SrcWidth:    128,
		SrcHeight:   64,
		InputWidth:  64,
		InputHeight: 64,
		ScaleX:      0.5,
		ScaleY:      0.5,
		PadLeft:     0,
		PadTop:      0,
	}

	const (
		n          = 84
		numClasses = 3
		attrs      = 5 + numClasses
	)
	data := make([]float32, n*attrs)

	// Place detection at stride 16, row 1, col 2 (index 64 + 1*4 + 2 = 70):
	// pred = [0.5, 0.5, ln(2), ln(1)] -> cx = (2.5)*16 = 40, cy = (1.5)*16 = 24, bw = 32, bh = 16
	// box in canvas: [24, 16, 56, 32] -> in src (128x64, scale 0.5): [48, 32, 112, 64] -> norm [0.375, 0.5, 0.875, 1.0].
	off := 70 * attrs
	data[off+0] = 0.5
	data[off+1] = 0.5
	data[off+2] = float32(math.Log(2))
	data[off+3] = float32(math.Log(1))
	data[off+4] = 0.9 // obj
	data[off+5] = 0.8 // class 0 ("person") -> score 0.72
	data[off+6] = 0.1

	// Place overlapping lower-score detection at stride 32, row 0, col 1 (idx 81)
	// with the same box to verify NMS suppression.
	off2 := 81 * attrs
	data[off2+0] = 0.25 // (1+0.25)*32 = 40
	data[off2+1] = 0.75 // (0+0.75)*32 = 24
	data[off2+2] = 0    // exp(0)*32 = 32
	data[off2+3] = float32(math.Log(0.5))
	data[off2+4] = 0.8
	data[off2+5] = 0.5 // class 0 -> score 0.40 (suppressed by 0.72)

	// Place different-class detection at stride 8, row 1, col 1 (idx 9) to verify class filter and multi-class.
	off3 := 9 * attrs
	data[off3+0] = 0
	data[off3+1] = 0
	data[off3+2] = 0 // 8
	data[off3+3] = 0 // 8
	data[off3+4] = 0.95
	data[off3+7] = 0.9 // class 2 ("car") -> score 0.855

	m := NewYOLOModel(
		WithYOLOType(YOLOX),
		WithYOLOInputSize(64),
		WithYOLOScoreThreshold(0.25),
		WithYOLOIoUThreshold(0.45),
		WithYOLOLabels([]string{"person", "bicycle", "car"}),
	)
	regions, err := m.Decode([]ort.Tensor{{
		Name:    "output0",
		Shape:   []int64{1, n, attrs},
		Float32: data,
	}}, meta)
	require.NoError(t, err)
	require.Len(t, regions, 2)

	assert.Equal(t, "car", regions[0].Name)
	assert.InDelta(t, 0.855, regions[0].Score, 1e-4)
	assertRegionBox(t, regions[1], "person", 0.72, 0.375, 0.5, 0.875, 1.0)

	t.Run("4-stride YOLOX and class allowlist", func(t *testing.T) {
		// 64x64 with 4 strides {8,16,32,64} -> 64 + 16 + 4 + 1 = 85 cells.
		data4 := make([]float32, 85*attrs)
		// Last cell (idx 84) is stride 64, row 0, col 0.
		o := 84 * attrs
		data4[o+0] = 0.5
		data4[o+1] = 0.25
		data4[o+2] = float32(math.Log(0.5)) // bw = 32
		data4[o+3] = float32(math.Log(0.5)) // bh = 32
		data4[o+4] = 0.9
		data4[o+6] = 0.8 // bicycle

		mFiltered := NewYOLOModel(
			WithYOLOType(YOLOX),
			WithYOLOInputSize(64),
			WithYOLOLabels([]string{"person", "bicycle", "car"}),
			WithYOLOClasses("BICYCLE"),
		)
		res, err := mFiltered.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 85, attrs},
			Float32: data4,
		}}, meta)
		require.NoError(t, err)
		require.Len(t, res, 1)
		assert.Equal(t, "bicycle", res[0].Name)
	})

	t.Run("grid mismatch and 0-proposal guard when inputW%64 != 0", func(t *testing.T) {
		_, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 10, attrs},
			Float32: make([]float32, 10*attrs),
		}}, meta)
		assert.ErrorContains(t, err, "does not match FPN grid")

		// 416 % 64 != 0 -> g4 == 0; n == 0 must NOT falsely match g4 == 0.
		m416 := NewYOLOModel(WithYOLOType(YOLOX), WithYOLOInputSize(416))
		meta416 := PreprocessMeta{
			SrcWidth:    416,
			SrcHeight:   416,
			InputWidth:  416,
			InputHeight: 416,
			ScaleX:      1,
			ScaleY:      1,
		}
		_, err = m416.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 0, attrs},
			Float32: []float32{},
		}}, meta416)
		assert.ErrorContains(t, err, "does not match FPN grid")
	})
}

func TestYOLODecodeYOLOv8(t *testing.T) {
	meta := testLetterboxMeta()

	t.Run("channel-first [1, 4+C, N] with centered letterbox undo and NMS", func(t *testing.T) {
		// 3 classes -> attrs=7, 4 proposals.
		const (
			attrs = 7
			n     = 4
		)
		data := make([]float32, attrs*n)
		setProp := func(i int, cx, cy, bw, bh, c0, c1, c2 float32) {
			data[0*n+i] = cx
			data[1*n+i] = cy
			data[2*n+i] = bw
			data[3*n+i] = bh
			data[4*n+i] = c0
			data[5*n+i] = c1
			data[6*n+i] = c2
		}
		// Prop 0: person at canvas [64, 192, 320, 448] -> unpadded [64, 32, 320, 288] -> src [100, 50, 500, 450] -> norm [0.1, 0.1, 0.5, 0.9].
		setProp(0, 192, 320, 256, 256, 0.9, 0.1, 0.05)
		// Prop 1: overlapping person (lower score -> suppressed).
		setProp(1, 196, 320, 256, 256, 0.6, 0.05, 0.05)
		// Prop 2: overlapping car (different class -> kept).
		setProp(2, 192, 320, 256, 256, 0.05, 0.05, 0.8)
		// Prop 3: NaN score -> skipped.
		setProp(3, 320, 320, 100, 100, float32(math.NaN()), 0.1, 0.1)

		m := NewYOLOModel(
			WithYOLOType(YOLOv8),
			WithYOLOScoreThreshold(0.25),
			WithYOLOIoUThreshold(0.45),
			WithYOLOLabels([]string{"person", "bicycle", "car"}),
		)
		regions, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, attrs, n},
			Float32: data,
		}}, meta)
		require.NoError(t, err)
		require.Len(t, regions, 2)

		assertRegionBox(t, regions[0], "person", 0.9, 0.1, 0.1, 0.5, 0.9)
		assert.Equal(t, "car", regions[1].Name)
		assert.InDelta(t, 0.8, regions[1].Score, 1e-4)
	})

	t.Run("transposed proposal-first [1, N, 4+C] including 1-class [1, 8400, 5]", func(t *testing.T) {
		const (
			n     = 10
			attrs = 7
		)
		data := make([]float32, n*attrs)
		off := 2 * attrs
		data[off+0] = 192
		data[off+1] = 320
		data[off+2] = 256
		data[off+3] = 256
		data[off+5] = 0.85

		m := NewYOLOModel(
			WithYOLOType(YOLOv8),
			WithYOLOLabels([]string{"person", "bicycle", "car"}),
		)
		regions, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, n, attrs},
			Float32: data,
		}}, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assertRegionBox(t, regions[0], "bicycle", 0.85, 0.1, 0.1, 0.5, 0.9)

		// Auto-detected 1-class transposed [1, 8400, 5]
		data1 := make([]float32, 8400*5)
		copy(data1[5*5:], []float32{192, 320, 256, 256, 0.91})
		mAuto := NewYOLOModel(WithYOLOLabels([]string{"face"}))
		regions, err = mAuto.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 8400, 5},
			Float32: data1,
		}}, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assertRegionBox(t, regions[0], "face", 0.91, 0.1, 0.1, 0.5, 0.9)
	})

	t.Run("empty 0-proposal outputs return nil cleanly", func(t *testing.T) {
		m := NewYOLOModel(WithYOLOType(YOLOv8))
		for _, shape := range [][]int64{{1, 84, 0}, {1, 0, 84}, {1, 0, 5}} {
			regions, err := m.Decode([]ort.Tensor{{
				Name:    "output0",
				Shape:   shape,
				Float32: []float32{},
			}}, meta)
			require.NoError(t, err)
			assert.Nil(t, regions)
		}
	})
}

func TestYOLODecodeYOLOv5(t *testing.T) {
	meta := testLetterboxMeta()

	const attrs = 8 // 4 box + 1 obj + 3 classes
	data := []float32{
		// prop 0: person, obj=0.9, cls0=0.8 -> score 0.72
		192, 320, 256, 256, 0.9, 0.8, 0.1, 0.05,
		// prop 1: overlapping person, obj=0.8, cls0=0.6 -> score 0.48 (suppressed)
		194, 320, 256, 256, 0.8, 0.6, 0.1, 0.05,
		// prop 2: below threshold, obj=0.2, cls1=0.9 -> score 0.18
		400, 320, 100, 100, 0.2, 0.1, 0.9, 0.05,
	}

	m := NewYOLOModel(
		WithYOLOType(YOLOv5),
		WithYOLOScoreThreshold(0.25),
		WithYOLOIoUThreshold(0.45),
		WithYOLOLabels([]string{"person", "bicycle", "car"}),
	)
	regions, err := m.Decode([]ort.Tensor{{
		Name:    "output0",
		Shape:   []int64{1, 3, attrs},
		Float32: data,
	}}, meta)
	require.NoError(t, err)
	require.Len(t, regions, 1)
	assertRegionBox(t, regions[0], "person", 0.72, 0.1, 0.1, 0.5, 0.9)

	t.Run("empty [1, 0, 85] returns nil cleanly", func(t *testing.T) {
		regions, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 0, 85},
			Float32: []float32{},
		}}, meta)
		require.NoError(t, err)
		assert.Nil(t, regions)
	})
}

func TestYOLODecodeYOLOv10(t *testing.T) {
	meta := testLetterboxMeta()

	// Overlapping same-class detections must NOT be suppressed by NMS in YOLOv10,
	// and must be returned sorted descending by score.
	data := []float32{
		64, 192, 320, 448, 0.75, 0,
		66, 192, 320, 448, 0.92, 0,
		100, 200, 200, 300, 0.10, 2, // below threshold
		100, 200, 200, 300, 0.99, float32(math.NaN()), // invalid NaN class
		100, 200, 200, 300, 0.98, -1, // negative class ID skipped
		100, 200, 200, 300, 0.97, 1e20, // overflow class ID skipped
		320, 192, 576, 448, 0.80, 9, // out-of-range label -> class_9
	}

	m := NewYOLOModel(
		WithYOLOType(YOLOv10),
		WithYOLOScoreThreshold(0.25),
		WithYOLOLabels([]string{"person", "bicycle", "car"}),
	)
	regions, err := m.Decode([]ort.Tensor{{
		Name:    "output0",
		Shape:   []int64{1, 7, 6},
		Float32: data,
	}}, meta)
	require.NoError(t, err)
	require.Len(t, regions, 3)

	assert.Equal(t, "person", regions[0].Name)
	assert.InDelta(t, 0.92, regions[0].Score, 1e-4)
	assert.Equal(t, "class_9", regions[1].Name)
	assert.InDelta(t, 0.80, regions[1].Score, 1e-4)
	assertRegionBox(t, regions[2], "person", 0.75, 0.1, 0.1, 0.5, 0.9)

	t.Run("empty [1, 0, 6] returns nil cleanly for explicit and auto", func(t *testing.T) {
		for _, model := range []*YOLOModel{m, NewYOLOModel()} {
			regions, err := model.Decode([]ort.Tensor{{
				Name:    "output0",
				Shape:   []int64{1, 0, 6},
				Float32: []float32{},
			}}, meta)
			require.NoError(t, err)
			assert.Nil(t, regions)
		}
	})
}

func TestYOLODecodeErrorsAndAutoFallback(t *testing.T) {
	meta := PreprocessMeta{
		SrcWidth:    640,
		SrcHeight:   640,
		InputWidth:  640,
		InputHeight: 640,
		ScaleX:      1,
		ScaleY:      1,
	}

	t.Run("auto resolves small-N YOLOv10 from runtime tensor shape without prior Configure", func(t *testing.T) {
		m := NewYOLOModel()
		regions, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 3, 6},
			Float32: append([]float32{64, 64, 320, 320, 0.88, 0}, make([]float32, 2*6)...),
		}}, meta)
		require.NoError(t, err)
		require.Len(t, regions, 1)
		assert.Equal(t, "person", regions[0].Name)
	})

	t.Run("auto rejects runtime YOLOX detection when preprocessing was not configured for YOLOX", func(t *testing.T) {
		m := NewYOLOModel()
		_, err := m.Decode([]ort.Tensor{{
			Name:    "output0",
			Shape:   []int64{1, 8400, 85},
			Float32: make([]float32, 8400*85),
		}}, meta)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "WithYOLOType(YOLOX)")
		assert.Contains(t, err.Error(), "-vision-object-type yolox")
	})

	t.Run("error cases", func(t *testing.T) {
		m := NewYOLOModel(WithYOLOType(YOLOv8))
		_, err := m.Decode(nil, PreprocessMeta{})
		assert.ErrorContains(t, err, "invalid preprocess metadata")

		_, err = m.Decode([]ort.Tensor{
			{Name: "a", Shape: []int64{1, 5, 1}, Float32: make([]float32, 5)},
			{Name: "b", Shape: []int64{1, 5, 1}, Float32: make([]float32, 5)},
		}, meta)
		assert.ErrorContains(t, err, "missing output tensor")

		_, err = m.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{1, 5, 1}, Int64: make([]int64, 5)}}, meta)
		assert.ErrorContains(t, err, "must be float32")

		_, err = m.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{2, 84, 1}, Float32: make([]float32, 168)}}, meta)
		assert.ErrorContains(t, err, "unsupported batch size")

		_, err = m.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{0, 84, 1}, Float32: []float32{}}}, meta)
		assert.ErrorContains(t, err, "unsupported batch size")

		_, err = m.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{1, 5, 4}, Float32: make([]float32, 3)}}, meta)
		assert.ErrorContains(t, err, "smaller than")

		_, err = m.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{1, 2, 2}, Float32: make([]float32, 4)}}, meta)
		assert.ErrorContains(t, err, "at least 5 attributes")

		m5 := NewYOLOModel(WithYOLOType(YOLOv5))
		_, err = m5.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{1, 2, 5}, Float32: make([]float32, 10)}}, meta)
		assert.ErrorContains(t, err, "at least 6 attributes")

		m10 := NewYOLOModel(WithYOLOType(YOLOv10))
		_, err = m10.Decode([]ort.Tensor{{Name: "output0", Shape: []int64{1, 2, 5}, Float32: make([]float32, 10)}}, meta)
		assert.ErrorContains(t, err, "requires 6 attributes")
	})
}
