package imagorvision

import (
	"context"
	"math"
	"net/http"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func pbVarint(v uint64) []byte {
	var buf []byte
	for v >= 0x80 {
		buf = append(buf, byte(v)|0x80)
		v >>= 7
	}
	return append(buf, byte(v))
}

func pbTag(field uint64, wire uint64) []byte {
	return pbVarint((field << 3) | wire)
}

func pbFieldVarint(field uint64, v int64) []byte {
	return append(pbTag(field, 0), pbVarint(uint64(v))...)
}

func pbFieldBytes(field uint64, b []byte) []byte {
	out := pbTag(field, 2)
	out = append(out, pbVarint(uint64(len(b)))...)
	return append(out, b...)
}

func pbFieldString(field uint64, s string) []byte {
	return pbFieldBytes(field, []byte(s))
}

func onnxValueInfoFloat(name string, dims []int64) []byte {
	var shape []byte
	for _, d := range dims {
		var dim []byte
		if d > 0 {
			dim = pbFieldVarint(1, d)
		} else {
			dim = pbFieldString(2, "dyn")
		}
		shape = append(shape, pbFieldBytes(1, dim)...)
	}
	var tensorType []byte
	tensorType = append(tensorType, pbFieldVarint(1, 1)...)
	tensorType = append(tensorType, pbFieldBytes(2, shape)...)
	typeProto := pbFieldBytes(1, tensorType)

	var vi []byte
	vi = append(vi, pbFieldString(1, name)...)
	vi = append(vi, pbFieldBytes(2, typeProto)...)
	return vi
}

func onnxNode(opType, name string, inputs, outputs []string, attrs ...[]byte) []byte {
	var n []byte
	for _, in := range inputs {
		n = append(n, pbFieldString(1, in)...)
	}
	for _, out := range outputs {
		n = append(n, pbFieldString(2, out)...)
	}
	n = append(n, pbFieldString(3, name)...)
	n = append(n, pbFieldString(4, opType)...)
	for _, a := range attrs {
		n = append(n, pbFieldBytes(5, a)...)
	}
	return n
}

func onnxIntsAttr(name string, vals ...int64) []byte {
	var a []byte
	a = append(a, pbFieldString(1, name)...)
	for _, v := range vals {
		a = append(a, pbFieldVarint(8, v)...)
	}
	a = append(a, pbFieldVarint(20, 7)...)
	return a
}

// buildTestPoolONNX builds a minimal ONNX ModelProto (IR v7, opset 11) with
// GlobalAveragePool -> Flatten -> [1, 3] under outputName. Passing size <= 0
// declares dynamic spatial dims [-1, -1].
func buildTestPoolONNX(inputName string, size int64, outputName string, with3DHidden bool) []byte {
	var graph []byte
	graph = append(graph, pbFieldBytes(1, onnxNode("GlobalAveragePool", "gap", []string{inputName}, []string{"gap_out"}))...)
	graph = append(graph, pbFieldBytes(1, onnxNode("Flatten", "flatten", []string{"gap_out"}, []string{outputName}))...)
	if with3DHidden {
		graph = append(graph, pbFieldBytes(1, onnxNode(
			"Squeeze",
			"squeeze_hidden",
			[]string{"gap_out"},
			[]string{"last_hidden_state"},
			onnxIntsAttr("axes", 3),
		))...)
	}
	graph = append(graph, pbFieldString(2, "test_pool_graph")...)
	graph = append(graph, pbFieldBytes(11, onnxValueInfoFloat(inputName, []int64{1, 3, size, size}))...)
	if with3DHidden {
		graph = append(graph, pbFieldBytes(12, onnxValueInfoFloat("last_hidden_state", []int64{1, 3, 1}))...)
	}
	graph = append(graph, pbFieldBytes(12, onnxValueInfoFloat(outputName, []int64{1, 3}))...)

	opset := pbFieldVarint(2, 11)

	var model []byte
	model = append(model, pbFieldVarint(1, 7)...)
	model = append(model, pbFieldBytes(7, graph)...)
	model = append(model, pbFieldBytes(8, opset)...)
	return model
}

func makeRGBBlob(w, h int, r, g, b byte) *imagor.Blob {
	buf := make([]byte, w*h*3)
	for i := 0; i < len(buf); i += 3 {
		buf[i+0] = r
		buf[i+1] = g
		buf[i+2] = b
	}
	return imagor.NewBlobFromMemory(buf, w, h, 3)
}

type countingAnnotatorModel struct {
	inner          AnnotatorModel
	configureCalls atomic.Int64
	prepareCalls   atomic.Int64
	calls          atomic.Int64
	fn             func(outputs []ort.Tensor, state any) (any, error)
}

func (m *countingAnnotatorModel) Configure(info SessionInfo) error {
	m.configureCalls.Add(1)
	if cfg, ok := m.inner.(ModelConfigurator); ok {
		return cfg.Configure(info)
	}
	return nil
}

func (m *countingAnnotatorModel) canonicalArgs(args string) (string, error) {
	if canon, ok := m.inner.(annotatorArgsCanonicalizer); ok {
		return canon.canonicalArgs(args)
	}
	return args, nil
}

func (m *countingAnnotatorModel) Prepare(pixels []byte, w, h, bands int, args string) ([]ort.Tensor, any, error) {
	m.prepareCalls.Add(1)
	return m.inner.Prepare(pixels, w, h, bands, args)
}

func (m *countingAnnotatorModel) OutputNames() []string {
	return m.inner.OutputNames()
}

func (m *countingAnnotatorModel) Decode(outputs []ort.Tensor, state any) (any, error) {
	m.calls.Add(1)
	if m.fn != nil {
		return m.fn(outputs, state)
	}
	return m.inner.Decode(outputs, state)
}

type customClonableAnnotation struct {
	Tags []string
}

func (c *customClonableAnnotation) Clone() any {
	return &customClonableAnnotation{
		Tags: slices.Clone(c.Tags),
	}
}

func TestAnnotatorLifecycleAndGuards(t *testing.T) {
	onnxBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)

	t.Run("startup and shutdown are idempotent", func(t *testing.T) {
		a := NewEmbedAnnotator("", WithModelBytes(onnxBytes))
		assert.Equal(t, "embed", a.Name())
		require.NoError(t, a.Shutdown(context.Background()))

		require.NoError(t, a.Startup(context.Background()))
		require.NoError(t, a.Startup(context.Background()))

		require.NoError(t, a.Shutdown(context.Background()))
		require.NoError(t, a.Shutdown(context.Background()))
	})

	t.Run("startup rejects invalid annotator names", func(t *testing.T) {
		for _, badName := range []string{
			"",
			"   ",
			" embed ",
			"my embed",
			"embed:v2",
			"embed(1)",
			"embed/x",
			"embed,y",
			"embed\n",
		} {
			err := NewAnnotator(badName, NewEmbedModel(), WithModelBytes(onnxBytes)).Startup(context.Background())
			require.Error(t, err, "name=%q", badName)
			assert.Contains(t, err.Error(), "name", "name=%q", badName)
		}
	})

	t.Run("startup validation failures", func(t *testing.T) {
		err := NewAnnotator("embed", nil, WithModelBytes(onnxBytes)).Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "model is nil")

		err = NewAnnotator("embed", (*EmbedModel)(nil), WithModelBytes(onnxBytes)).Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "model is nil")

		err = NewAnnotator("embed", NewEmbedModel()).Startup(context.Background())
		require.Error(t, err)

		err = NewEmbedAnnotator("", WithModelBytes([]byte("corrupt"))).Startup(context.Background())
		require.Error(t, err)

		counter := &countingAnnotatorModel{inner: NewEmbedModel()}
		a := NewAnnotator("embed", counter, WithModelBytes(onnxBytes), WithCacheSize(math.MaxInt))
		err = a.Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cache size")
		assert.Equal(t, int64(0), counter.configureCalls.Load(), "overflowing cacheSize must fail before loading session or calling Configure")

		corruptWithCache := NewEmbedAnnotator("", WithModelBytes([]byte("corrupt")), WithCacheSize(16))
		require.Error(t, corruptWithCache.Startup(context.Background()))
		assert.Nil(t, corruptWithCache.runner.cache)
	})

	t.Run("isNilInterface rejects nil pointers and funcs but allows zero slice and map receivers", func(t *testing.T) {
		var nilFn func()
		var nilSlice []string
		var nilMap map[string]int

		assert.True(t, isNilInterface(nil))
		assert.True(t, isNilInterface((*EmbedModel)(nil)))
		assert.True(t, isNilInterface(nilFn))
		assert.False(t, isNilInterface(NewEmbedModel()))
		assert.False(t, isNilInterface(nilSlice))
		assert.False(t, isNilInterface(nilMap))
	})

	t.Run("NewClassifyAnnotator wires default ClassifyModel and options", func(t *testing.T) {
		clsBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)
		a := NewClassifyAnnotator("/models/cls.onnx", WithThreads(2))
		assert.Equal(t, "classify", a.Name())
		assert.Equal(t, "/models/cls.onnx", a.runner.modelPath)
		assert.Equal(t, 2, a.runner.intraOpThreads)
		assert.IsType(t, &ClassifyModel{}, a.model)

		aLive := NewClassifyAnnotator("/ignored.onnx", WithModelBytes(clsBytes))
		require.NoError(t, aLive.Startup(context.Background()))
		defer func() { require.NoError(t, aLive.Shutdown(context.Background())) }()

		val, err := aLive.Annotate(context.Background(), "img.jpg", makeRGBBlob(16, 16, 255, 0, 0), "2")
		require.NoError(t, err)
		preds, ok := val.([]ClassifyPrediction)
		require.True(t, ok)
		require.Len(t, preds, 2)
		assert.Equal(t, "class_0", preds[0].Name)
	})

	t.Run("model source options are last-option-wins", func(t *testing.T) {
		a1 := NewEmbedAnnotator("/first.onnx", WithModelBytes(onnxBytes))
		assert.Equal(t, "embed", a1.Name())
		assert.Equal(t, "", a1.runner.modelPath)
		assert.NotEmpty(t, a1.runner.modelBytes)

		a2 := NewEmbedAnnotator("", WithModelBytes(onnxBytes), WithModelPath("/override.onnx"))
		assert.Equal(t, "/override.onnx", a2.runner.modelPath)
		assert.Nil(t, a2.runner.modelBytes)
	})

	t.Run("not started, invalid blobs, canceled context, and multi-frame frame 0", func(t *testing.T) {
		counter := &countingAnnotatorModel{
			inner: NewEmbedModel(WithEmbedPreprocess(PreprocessRaw)),
		}
		a := NewAnnotator("embed", counter, WithModelBytes(onnxBytes), WithCacheSize(16))
		_, err := a.Annotate(context.Background(), "img.jpg", makeRGBBlob(16, 16, 255, 0, 0), "")
		assert.ErrorIs(t, err, ErrNotStarted)

		require.NoError(t, a.Startup(context.Background()))

		for _, badBlob := range []*imagor.Blob{
			nil,
			imagor.NewBlobFromBytes([]byte("raw")),
			imagor.NewBlobFromMemory(make([]byte, 10), 10, 10, 3),
			imagor.NewBlobFromMemory(make([]byte, 10*10*3+1), 10, 10, 3),
			imagor.NewBlobFromMemory(make([]byte, 100), 10, 10, 1),
		} {
			val, err := a.Annotate(context.Background(), "img.jpg", badBlob, "")
			assert.NoError(t, err)
			assert.Nil(t, val)
		}

		single := makeRGBBlob(16, 16, 200, 100, 50)
		frame0, w, h, bands, ok := single.Memory()
		require.True(t, ok)
		stacked := make([]byte, len(frame0)*2)
		copy(stacked, frame0)
		multi := imagor.NewBlobFromMemory(stacked, w, h, bands)

		v1, err := a.Annotate(context.Background(), "", single, "")
		require.NoError(t, err)
		a.runner.cache.Wait()

		// Nil context succeeds without panicking (both on cache hit and inference).
		var nilCtx context.Context
		vNilHit, err := a.Annotate(nilCtx, "", single, "")
		require.NoError(t, err)
		assert.Equal(t, v1, vNilHit)

		vNilRun, err := a.Annotate(nilCtx, "", makeRGBBlob(16, 16, 10, 20, 30), "")
		require.NoError(t, err)
		assert.NotNil(t, vNilRun)
		assert.Equal(t, int64(2), counter.calls.Load())

		// Canceled context fails before cache lookup even when entry is cached.
		canceledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err = a.Annotate(canceledCtx, "", single, "")
		assert.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, int64(2), counter.calls.Load())

		v2, err := a.Annotate(context.Background(), "", multi, "")
		require.NoError(t, err)
		assert.Equal(t, v1, v2)

		require.NoError(t, a.Shutdown(context.Background()))
		_, err = a.Annotate(context.Background(), "img.jpg", single, "")
		assert.ErrorIs(t, err, ErrNotStarted)
	})
}

func TestAnnotatorRealONNXEmbedAndClassify(t *testing.T) {
	t.Run("embed auto-selects 2D pooler_output over 3D last_hidden_state", func(t *testing.T) {
		hfBytes := buildTestPoolONNX("pixel_values", 16, "pooler_output", true)
		model := NewEmbedModel(WithEmbedPreprocess(PreprocessRaw))
		a := NewAnnotator("embed", model, WithModelBytes(hfBytes), WithThreads(1))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		assert.Equal(t, []string{"pooler_output"}, model.OutputNames())
		assert.Equal(t, 16, model.inputSize)

		val, err := a.Annotate(context.Background(), "red.jpg", makeRGBBlob(32, 24, 255, 0, 0), "")
		require.NoError(t, err)
		res, ok := val.(EmbedResult)
		require.True(t, ok)
		assert.Equal(t, 3, res.Dimensions)
		require.Len(t, res.Values, 3)
		assert.InDelta(t, 1.0, float64(res.Values[0]), 1e-5)
		assert.InDelta(t, 0.0, float64(res.Values[1]), 1e-5)
		assert.InDelta(t, 0.0, float64(res.Values[2]), 1e-5)
	})

	t.Run("dynamic spatial shape uses configured input size and static mismatch fails Startup", func(t *testing.T) {
		dynBytes := buildTestPoolONNX("pixel_values", -1, "image_embeds", false)
		model := NewEmbedModel(WithEmbedPreprocess(PreprocessRaw), WithEmbedInputSize(24))
		a := NewAnnotator("embed", model, WithModelBytes(dynBytes))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		assert.Equal(t, 24, model.inputSize)
		val, err := a.Annotate(context.Background(), "green.jpg", makeRGBBlob(16, 16, 0, 255, 0), "")
		require.NoError(t, err)
		res := val.(EmbedResult)
		assert.Equal(t, 3, res.Dimensions)
		assert.InDelta(t, 1.0, float64(res.Values[1]), 1e-5)

		staticBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)
		mismatch := NewAnnotator("embed", NewEmbedModel(WithEmbedInputSize(24)), WithModelBytes(staticBytes))
		err = mismatch.Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not match")
	})

	t.Run("classify ranks dominant color channel first", func(t *testing.T) {
		clsBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)
		model := NewClassifyModel(
			WithClassifyPreprocess(PreprocessRaw),
			WithClassifyLabels([]string{"red", "green", "blue"}),
		)
		a := NewAnnotator("classify", model, WithModelBytes(clsBytes))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		val, err := a.Annotate(context.Background(), "blue.jpg", makeRGBBlob(24, 24, 10, 20, 250), "2")
		require.NoError(t, err)
		preds, ok := val.([]ClassifyPrediction)
		require.True(t, ok)
		require.Len(t, preds, 2)
		assert.Equal(t, "blue", preds[0].Name)
		assert.Greater(t, preds[0].Score, preds[1].Score)
	})
}

func TestAnnotatorContentHashCacheDebugAndConcurrency(t *testing.T) {
	clsBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)
	core, logs := observer.New(zap.DebugLevel)
	logger := zap.New(core)

	counter := &countingAnnotatorModel{
		inner: NewClassifyModel(
			WithClassifyPreprocess(PreprocessRaw),
			WithClassifyLabels([]string{"red", "green", "blue"}),
		),
	}
	a := NewAnnotator(
		"classify",
		counter,
		WithModelBytes(clsBytes),
		WithCacheSize(64),
		WithLogger(logger),
		WithDebug(true),
	)
	require.NoError(t, a.Startup(context.Background()))
	defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

	red := makeRGBBlob(16, 16, 255, 0, 0)
	blue := makeRGBBlob(16, 16, 0, 0, 255)

	vRed1, err := a.Annotate(context.Background(), "same.jpg", red, "2")
	require.NoError(t, err)
	assert.Equal(t, int64(1), counter.calls.Load())
	predsRed := vRed1.([]ClassifyPrediction)
	require.Len(t, predsRed, 2)
	assert.Equal(t, "red", predsRed[0].Name)
	a.runner.cache.Wait()

	origName := predsRed[0].Name
	predsRed[0].Name = "mutated"
	vRed2, err := a.Annotate(context.Background(), "other.jpg", red, "2")
	require.NoError(t, err)
	assert.Equal(t, int64(1), counter.calls.Load())
	assert.Equal(t, origName, vRed2.([]ClassifyPrediction)[0].Name)

	vBlue, err := a.Annotate(context.Background(), "same.jpg", blue, "2")
	require.NoError(t, err)
	assert.Equal(t, int64(2), counter.calls.Load())
	assert.Equal(t, "blue", vBlue.([]ClassifyPrediction)[0].Name)

	vRedTop1, err := a.Annotate(context.Background(), "same.jpg", red, "1")
	require.NoError(t, err)
	assert.Equal(t, int64(3), counter.calls.Load())
	assert.Len(t, vRedTop1.([]ClassifyPrediction), 1)

	entries := logs.FilterMessage("vision annotate").All()
	require.GreaterOrEqual(t, len(entries), 4)
	fields := entries[0].ContextMap()
	assert.Equal(t, "classify", fields["name"])
	assert.Contains(t, fields, "width")
	assert.Contains(t, fields, "height")
	assert.Contains(t, fields, "took")

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := range 8 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			blob := red
			if idx%2 == 1 {
				blob = blue
			}
			_, err := a.Annotate(context.Background(), "concurrent.jpg", blob, "2")
			if err != nil {
				errs <- err
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestAnnotatorCacheNilAndTTL(t *testing.T) {
	onnxBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)

	t.Run("nil annotation values are not cached", func(t *testing.T) {
		counter := &countingAnnotatorModel{
			inner: NewEmbedModel(WithEmbedPreprocess(PreprocessRaw)),
			fn: func([]ort.Tensor, any) (any, error) {
				return nil, nil
			},
		}
		a := NewAnnotator("embed", counter, WithModelBytes(onnxBytes), WithCacheSize(16))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 100, 100, 100)
		v1, err := a.Annotate(context.Background(), "a.jpg", blob, "")
		require.NoError(t, err)
		assert.Nil(t, v1)
		a.runner.cache.Wait()

		v2, err := a.Annotate(context.Background(), "a.jpg", blob, "")
		require.NoError(t, err)
		assert.Nil(t, v2)
		assert.Equal(t, int64(2), counter.calls.Load())
	})

	t.Run("cache TTL expires entries", func(t *testing.T) {
		const ttl = 150 * time.Millisecond
		counter := &countingAnnotatorModel{
			inner: NewEmbedModel(WithEmbedPreprocess(PreprocessRaw)),
		}
		a := NewAnnotator(
			"embed",
			counter,
			WithModelBytes(onnxBytes),
			WithCacheSize(16),
			WithCacheTTL(ttl),
		)
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 200, 50, 10)
		v1, err := a.Annotate(context.Background(), "ttl.jpg", blob, "")
		require.NoError(t, err)
		assert.Equal(t, int64(1), counter.calls.Load())
		a.runner.cache.Wait()

		r1 := v1.(EmbedResult)
		orig0 := r1.Values[0]
		r1.Values[0] = -99

		vHit, err := a.Annotate(context.Background(), "ttl.jpg", blob, "")
		require.NoError(t, err)
		assert.Equal(t, int64(1), counter.calls.Load())
		assert.Equal(t, orig0, vHit.(EmbedResult).Values[0])

		require.Eventually(t, func() bool {
			_, err := a.Annotate(context.Background(), "ttl.jpg", blob, "")
			return err == nil && counter.calls.Load() >= 2
		}, 2*time.Second, 10*time.Millisecond)
	})

	t.Run("custom Clone() values are isolated in cache and typed-nil cloners do not panic", func(t *testing.T) {
		counter := &countingAnnotatorModel{
			inner: NewEmbedModel(WithEmbedPreprocess(PreprocessRaw)),
			fn: func([]ort.Tensor, any) (any, error) {
				return &customClonableAnnotation{Tags: []string{"sunny", "beach"}}, nil
			},
		}
		a := NewAnnotator("tags", counter, WithModelBytes(onnxBytes), WithCacheSize(16))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 10, 20, 30)
		v1, err := a.Annotate(context.Background(), "beach.jpg", blob, "")
		require.NoError(t, err)
		a.runner.cache.Wait()

		first := v1.(*customClonableAnnotation)
		first.Tags[0] = "mutated"

		v2, err := a.Annotate(context.Background(), "beach.jpg", blob, "")
		require.NoError(t, err)
		assert.Equal(t, int64(1), counter.calls.Load())
		assert.Equal(t, []string{"sunny", "beach"}, v2.(*customClonableAnnotation).Tags)

		var nilCustom *customClonableAnnotation
		assert.Equal(t, nilCustom, cloneAnnotationValue(nilCustom))

		var nilEmbed *EmbedResult
		assert.Equal(t, nilEmbed, cloneAnnotationValue(nilEmbed))

		origVal := EmbedResult{Dimensions: 2, Values: []float32{3, 4}}
		clonedVal := cloneAnnotationValue(origVal).(EmbedResult)
		clonedVal.Values[0] = 99
		assert.Equal(t, float32(3), origVal.Values[0])

		orig := &EmbedResult{Dimensions: 2, Values: []float32{1, 2}}
		cloned := cloneAnnotationValue(orig).(*EmbedResult)
		require.NotSame(t, orig, cloned)
		cloned.Values[0] = 42
		assert.Equal(t, float32(1), orig.Values[0])
	})
}

func TestAnnotatorCanonicalArgsAndFastFail(t *testing.T) {
	t.Run("classify default and whitespace-equivalent args share one cache entry", func(t *testing.T) {
		clsBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)
		counter := &countingAnnotatorModel{
			inner: NewClassifyModel(
				WithClassifyPreprocess(PreprocessRaw),
				WithClassifyLabels([]string{"red", "green", "blue"}),
				WithClassifyTopK(5),
			),
		}
		a := NewAnnotator("classify", counter, WithModelBytes(clsBytes), WithCacheSize(16))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 255, 0, 0)

		v1, err := a.Annotate(context.Background(), "img.jpg", blob, "")
		require.NoError(t, err)
		assert.Equal(t, int64(1), counter.prepareCalls.Load())
		assert.Equal(t, int64(1), counter.calls.Load())
		a.runner.cache.Wait()

		v2, err := a.Annotate(context.Background(), "img.jpg", blob, "5")
		require.NoError(t, err)
		assert.Equal(t, v1, v2)

		v3, err := a.Annotate(context.Background(), "img.jpg", blob, " 5 ")
		require.NoError(t, err)
		assert.Equal(t, v1, v3)
		assert.Equal(t, int64(1), counter.prepareCalls.Load())
		assert.Equal(t, int64(1), counter.calls.Load())
	})

	t.Run("embed whitespace-equivalent args share one cache entry and invalid args fail fast before Prepare", func(t *testing.T) {
		onnxBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)
		counter := &countingAnnotatorModel{
			inner: NewEmbedModel(WithEmbedPreprocess(PreprocessRaw)),
		}
		a := NewAnnotator("embed", counter, WithModelBytes(onnxBytes), WithCacheSize(16))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 255, 0, 0)

		_, err := a.Annotate(context.Background(), "img.jpg", blob, "bad")
		var imgErr imagor.Error
		require.ErrorAs(t, err, &imgErr)
		assert.Equal(t, http.StatusBadRequest, imgErr.Code)
		assert.Equal(t, int64(0), counter.prepareCalls.Load())
		assert.Equal(t, int64(0), counter.calls.Load())

		v1, err := a.Annotate(context.Background(), "img.jpg", blob, "")
		require.NoError(t, err)
		a.runner.cache.Wait()

		v2, err := a.Annotate(context.Background(), "img.jpg", blob, "  ")
		require.NoError(t, err)
		assert.Equal(t, v1, v2)
		assert.Equal(t, int64(1), counter.prepareCalls.Load())
		assert.Equal(t, int64(1), counter.calls.Load())
	})

	t.Run("classify invalid args fail fast with 400 without caching or breaking valid cache", func(t *testing.T) {
		clsBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)
		counter := &countingAnnotatorModel{
			inner: NewClassifyModel(
				WithClassifyPreprocess(PreprocessRaw),
				WithClassifyLabels([]string{"red", "green", "blue"}),
			),
		}
		a := NewAnnotator("classify", counter, WithModelBytes(clsBytes), WithCacheSize(16))
		require.NoError(t, a.Startup(context.Background()))
		defer func() { require.NoError(t, a.Shutdown(context.Background())) }()

		blob := makeRGBBlob(16, 16, 0, 255, 0)

		for _, badArgs := range []string{"0", "9999", "abc"} {
			_, err := a.Annotate(context.Background(), "img.jpg", blob, badArgs)
			var imgErr imagor.Error
			require.ErrorAs(t, err, &imgErr, "args=%q", badArgs)
			assert.Equal(t, http.StatusBadRequest, imgErr.Code, "args=%q", badArgs)
		}
		assert.Equal(t, int64(0), counter.prepareCalls.Load())
		assert.Equal(t, int64(0), counter.calls.Load())

		v1, err := a.Annotate(context.Background(), "img.jpg", blob, "2")
		require.NoError(t, err)
		require.Len(t, v1.([]ClassifyPrediction), 2)
		a.runner.cache.Wait()

		v2, err := a.Annotate(context.Background(), "img.jpg", blob, " 2 ")
		require.NoError(t, err)
		assert.Equal(t, v1, v2)
		assert.Equal(t, int64(1), counter.prepareCalls.Load())
		assert.Equal(t, int64(1), counter.calls.Load())
	})
}

type customMaxSideModel struct {
	AnnotatorModel
	maxSide int
}

func (m *customMaxSideModel) MaxSide() int {
	return m.maxSide
}

func TestAnnotatorMaxSide(t *testing.T) {
	embedBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)
	classifyBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)

	t.Run("delegates to EmbedModel and ClassifyModel before and after Startup", func(t *testing.T) {
		embedAnn := NewEmbedAnnotator("", WithModelBytes(embedBytes))
		assert.Equal(t, 672, embedAnn.MaxSide())
		require.NoError(t, embedAnn.Startup(context.Background()))
		defer func() { require.NoError(t, embedAnn.Shutdown(context.Background())) }()
		assert.Equal(t, 48, embedAnn.MaxSide())

		classifyAnn := NewClassifyAnnotator("", WithModelBytes(classifyBytes))
		assert.Equal(t, 672, classifyAnn.MaxSide())
		require.NoError(t, classifyAnn.Startup(context.Background()))
		defer func() { require.NoError(t, classifyAnn.Shutdown(context.Background())) }()
		assert.Equal(t, 48, classifyAnn.MaxSide())
	})

	t.Run("delegates to custom MaxSide model and returns 0 when unsupported or nil", func(t *testing.T) {
		custom := NewAnnotator("custom", &customMaxSideModel{
			AnnotatorModel: NewEmbedModel(),
			maxSide:        512,
		})
		assert.Equal(t, 512, custom.MaxSide())

		uncapped := NewAnnotator("uncapped", &countingAnnotatorModel{inner: NewEmbedModel()})
		assert.Equal(t, 0, uncapped.MaxSide())

		negative := NewAnnotator("negative", &customMaxSideModel{
			AnnotatorModel: NewEmbedModel(),
			maxSide:        -1,
		})
		assert.Equal(t, -1, negative.MaxSide())

		assert.Equal(t, 0, NewAnnotator("nil", nil).MaxSide())
		assert.Equal(t, 0, NewAnnotator("typed_nil", (*EmbedModel)(nil)).MaxSide())
	})

	t.Run("concurrent MaxSide with Startup, Annotate, and Shutdown is race-free", func(t *testing.T) {
		a := NewEmbedAnnotator("", WithModelBytes(embedBytes))
		defer func() { assert.NoError(t, a.Shutdown(context.Background())) }()

		doneCh := make(chan struct{})
		var stopOnce sync.Once
		var wg sync.WaitGroup
		stop := func() {
			stopOnce.Do(func() { close(doneCh) })
			wg.Wait()
		}
		defer stop()

		var unexpected atomic.Int64
		unexpected.Store(-1)
		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					select {
					case <-doneCh:
						return
					default:
						side := a.MaxSide()
						if side != 672 && side != 48 {
							unexpected.CompareAndSwap(-1, int64(side))
						}
						runtime.Gosched()
					}
				}
			}()
		}

		require.NoError(t, a.Startup(context.Background()))
		_, err := a.Annotate(context.Background(), "img.jpg", makeRGBBlob(16, 16, 255, 0, 0), "")
		require.NoError(t, err)
		require.NoError(t, a.Shutdown(context.Background()))
		stop()

		assert.Equal(t, int64(-1), unexpected.Load(), "unexpected MaxSide observed concurrently")
		assert.Equal(t, 48, a.MaxSide())
	})
}
