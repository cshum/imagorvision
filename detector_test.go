package imagorvision

import (
	"context"
	"image/jpeg"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/cshum/imagor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"
)

func loadJPEGMemoryBlob(t *testing.T, relPath string) *imagor.Blob {
	t.Helper()
	f, err := os.Open(filepath.Join(relPath))
	require.NoError(t, err)
	defer f.Close()

	img, err := jpeg.Decode(f)
	require.NoError(t, err)

	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	buf := make([]byte, w*h*3)
	for y := range h {
		for x := range w {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			i := (y*w + x) * 3
			buf[i+0] = byte(r >> 8)
			buf[i+1] = byte(g >> 8)
			buf[i+2] = byte(bl >> 8)
		}
	}
	return imagor.NewBlobFromMemory(buf, w, h, 3)
}

func makeSolidBlob(w, h, bands int) *imagor.Blob {
	buf := make([]byte, w*h*bands)
	for i := range buf {
		buf[i] = 128
	}
	return imagor.NewBlobFromMemory(buf, w, h, bands)
}

func TestDetectorLifecycle(t *testing.T) {
	t.Run("startup and shutdown are idempotent", func(t *testing.T) {
		d := NewYuNetDetector()
		require.NoError(t, d.Shutdown(context.Background()))

		require.NoError(t, d.Startup(context.Background()))
		require.NoError(t, d.Startup(context.Background()))

		require.NoError(t, d.Shutdown(context.Background()))
		require.NoError(t, d.Shutdown(context.Background()))
	})

	t.Run("YuNetModel uses embedded default bytes automatically", func(t *testing.T) {
		d := NewDetector(NewYuNetModel())
		require.NoError(t, d.Startup(context.Background()))
		require.NoError(t, d.Shutdown(context.Background()))
	})

	t.Run("model source options are last-option-wins", func(t *testing.T) {
		d1 := NewDetector(NewYuNetModel(), WithModelBytes(defaultYuNetModel), WithModelPath("/nonexistent.onnx"))
		assert.Equal(t, "/nonexistent.onnx", d1.runner.modelPath)
		assert.Nil(t, d1.runner.modelBytes)

		d2 := NewDetector(NewYuNetModel(), WithModelPath("/nonexistent.onnx"), WithModelBytes(defaultYuNetModel))
		assert.Equal(t, "", d2.runner.modelPath)
		assert.NotEmpty(t, d2.runner.modelBytes)
		require.NoError(t, d2.Startup(context.Background()))
		require.NoError(t, d2.Shutdown(context.Background()))
	})

	t.Run("bad model bytes fails startup", func(t *testing.T) {
		d := NewDetector(NewYuNetModel(), WithModelBytes([]byte("corrupt")))
		assert.Error(t, d.Startup(context.Background()))
	})

	t.Run("missing model source fails startup for models without embedded bytes", func(t *testing.T) {
		d := NewDetector(NewObjectModel())
		assert.Error(t, d.Startup(context.Background()))
	})

	t.Run("nil model fails startup", func(t *testing.T) {
		d := NewDetector(nil, WithModelBytes(defaultYuNetModel))
		assert.Error(t, d.Startup(context.Background()))
	})

	t.Run("overflowing cache size fails startup cleanly", func(t *testing.T) {
		d := NewYuNetDetector(WithCacheSize(math.MaxInt))
		err := d.Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "cache size")
	})
}

func TestDetectorGuards(t *testing.T) {
	d := NewYuNetDetector(WithCacheSize(16))

	_, err := d.Detect(context.Background(), "", makeSolidBlob(64, 64, 3))
	assert.ErrorIs(t, err, ErrNotStarted)

	require.NoError(t, d.Startup(context.Background()))

	regions, err := d.Detect(context.Background(), "", nil)
	assert.NoError(t, err)
	assert.Empty(t, regions)

	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromBytes([]byte("raw")))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromMemory(make([]byte, 10), 10, 10, 3))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	// Non-multiple extra trailing bytes are rejected.
	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromMemory(make([]byte, 10*10*3+1), 10, 10, 3))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromMemory(make([]byte, 100), 10, 10, 1))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	_, err = d.Detect(context.Background(), "cached.jpg", makeSolidBlob(64, 64, 3))
	require.NoError(t, err)

	require.NoError(t, d.Shutdown(context.Background()))
	_, err = d.Detect(context.Background(), "cached.jpg", makeSolidBlob(64, 64, 3))
	assert.ErrorIs(t, err, ErrNotStarted)
}

func TestDetectorRealYuNetOnPeopleJPG(t *testing.T) {
	d := NewYuNetDetector(WithThreads(1))
	require.NoError(t, d.Startup(context.Background()))
	defer func() { require.NoError(t, d.Shutdown(context.Background())) }()

	blob := loadJPEGMemoryBlob(t, "testdata/people.jpg")
	regions, err := d.Detect(context.Background(), "people.jpg", blob)
	require.NoError(t, err)
	t.Logf("detected %d faces on people.jpg: %+v", len(regions), regions)
	require.GreaterOrEqual(t, len(regions), 2, "expected at least 2 faces on testdata/people.jpg")

	for _, r := range regions {
		assert.Equal(t, "face", r.Name)
		assert.GreaterOrEqual(t, r.Score, 0.6)
		assert.LessOrEqual(t, r.Score, 1.0)
		assert.GreaterOrEqual(t, r.Left, 0.0)
		assert.GreaterOrEqual(t, r.Top, 0.0)
		assert.LessOrEqual(t, r.Right, 1.0)
		assert.LessOrEqual(t, r.Bottom, 1.0)
		assert.Greater(t, r.Right, r.Left)
		assert.Greater(t, r.Bottom, r.Top)
	}

	t.Run("multi-frame stacked buffer detects frame 0", func(t *testing.T) {
		frame0, w, h, bands, ok := blob.Memory()
		require.True(t, ok)
		stacked := make([]byte, len(frame0)*2)
		copy(stacked, frame0)
		multiFrameBlob := imagor.NewBlobFromMemory(stacked, w, h, bands)

		got, err := d.Detect(context.Background(), "", multiFrameBlob)
		require.NoError(t, err)
		require.Equal(t, len(regions), len(got))
	})
}

func TestDetectorCacheDebugAndConcurrency(t *testing.T) {
	core, logs := observer.New(zap.DebugLevel)
	logger := zap.New(core)

	d := NewYuNetDetector(
		WithCacheSize(32),
		WithLogger(logger),
		WithDebug(true),
	)
	require.NoError(t, d.Startup(context.Background()))
	defer func() { require.NoError(t, d.Shutdown(context.Background())) }()

	people := loadJPEGMemoryBlob(t, "testdata/people.jpg")
	solid := makeSolidBlob(64, 64, 3)

	// Empty imagePath skips cache: a subsequent call with solid pixels runs inference and returns 0 faces.
	rEmpty, err := d.Detect(context.Background(), "", people)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(rEmpty), 2)
	rEmptySolid, err := d.Detect(context.Background(), "", solid)
	require.NoError(t, err)
	assert.Empty(t, rEmptySolid)

	// Named imagePath populates cache and isolates caller mutations.
	r1, err := d.Detect(context.Background(), "people.jpg", people)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(r1), 2)
	d.runner.cache.Wait()

	origLeft := r1[0].Left
	r1[0].Left = 0.999
	r2, err := d.Detect(context.Background(), "people.jpg", solid)
	require.NoError(t, err)
	require.Equal(t, len(r1), len(r2))
	assert.Equal(t, origLeft, r2[0].Left)

	entries := logs.FilterMessage("vision detect").All()
	require.GreaterOrEqual(t, len(entries), 4)
	fields := entries[0].ContextMap()
	assert.Contains(t, fields, "width")
	assert.Contains(t, fields, "height")
	assert.Contains(t, fields, "regions")
	assert.Contains(t, fields, "took")

	var wg sync.WaitGroup
	errs := make(chan error, 6)
	for range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := d.Detect(context.Background(), "concurrent.jpg", solid)
			if err != nil {
				errs <- err
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestDetectorCacheTTL(t *testing.T) {
	const ttl = 150 * time.Millisecond
	d := NewYuNetDetector(
		WithCacheSize(32),
		WithCacheTTL(ttl),
	)
	require.NoError(t, d.Startup(context.Background()))
	defer func() { require.NoError(t, d.Shutdown(context.Background())) }()

	people := loadJPEGMemoryBlob(t, "testdata/people.jpg")
	solid := makeSolidBlob(64, 64, 3)

	r1, err := d.Detect(context.Background(), "ttl.jpg", people)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(r1), 2)
	d.runner.cache.Wait()

	// Immediately calling Detect with solid pixels returns cached faces.
	rHit, err := d.Detect(context.Background(), "ttl.jpg", solid)
	require.NoError(t, err)
	assert.Equal(t, len(r1), len(rHit))

	// After TTL elapses, Detect re-runs inference on solid pixels and returns no faces.
	time.Sleep(2 * ttl)
	rMiss, err := d.Detect(context.Background(), "ttl.jpg", solid)
	require.NoError(t, err)
	assert.Empty(t, rMiss)
}

func TestSanitizeRegions(t *testing.T) {
	in := []imagor.DetectorRegion{
		{Left: -0.2, Top: 0.1, Right: 1.5, Bottom: 0.9, Score: 0.8, Name: "face"},
		{Left: math.NaN(), Top: 0.1, Right: 0.5, Bottom: 0.5, Score: 0.9, Name: "face"},
		{Left: 0.5, Top: 0.1, Right: 0.5, Bottom: 0.5, Score: 0.9, Name: "face"},
		{Left: 0.1, Top: 0.2, Right: 0.3, Bottom: 0.4, Score: math.Inf(1), Name: "face"},
		{Left: 0.2, Top: 0.2, Right: 0.4, Bottom: 0.4, Score: math.MaxFloat64, Name: "face"},
	}
	out := sanitizeRegions(in)
	require.Len(t, out, 3)
	assert.Equal(t, 0.0, out[0].Left)
	assert.Equal(t, 1.0, out[0].Right)
	assert.Equal(t, 0.0, out[1].Score)
	assert.True(t, isFinite(out[2].Score))
	assert.Equal(t, math.MaxFloat64, out[2].Score)

	assert.Nil(t, sanitizeRegions([]imagor.DetectorRegion{
		{Left: math.NaN(), Top: 0, Right: 1, Bottom: 1, Score: 0.5, Name: "face"},
	}))
}
