package imagoronnx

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
		// Shutdown before Startup must be safe.
		require.NoError(t, d.Shutdown(context.Background()))

		require.NoError(t, d.Startup(context.Background()))
		// Second Startup is a no-op.
		require.NoError(t, d.Startup(context.Background()))

		require.NoError(t, d.Shutdown(context.Background()))
		// Second Shutdown is a no-op.
		require.NoError(t, d.Shutdown(context.Background()))
	})

	t.Run("bad model bytes fails startup", func(t *testing.T) {
		d := NewDetector(NewYuNetModel(), WithModelBytes([]byte("corrupt")))
		assert.Error(t, d.Startup(context.Background()))
	})

	t.Run("missing model source fails startup", func(t *testing.T) {
		d := NewDetector(NewYuNetModel())
		assert.Error(t, d.Startup(context.Background()))
	})

	t.Run("nil model fails startup", func(t *testing.T) {
		d := NewDetector(nil, WithModelBytes(defaultYuNetModel))
		assert.Error(t, d.Startup(context.Background()))
	})
}

func TestDetectorGuards(t *testing.T) {
	d := NewYuNetDetector()

	// Detect before Startup returns ErrNotStarted.
	_, err := d.Detect(context.Background(), "", makeSolidBlob(64, 64, 3))
	assert.ErrorIs(t, err, ErrNotStarted)

	require.NoError(t, d.Startup(context.Background()))

	// Nil blob returns nil, nil.
	regions, err := d.Detect(context.Background(), "", nil)
	assert.NoError(t, err)
	assert.Empty(t, regions)

	// Non-memory blob returns nil, nil.
	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromBytes([]byte("raw")))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	// Mismatched buffer length returns nil, nil.
	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromMemory(make([]byte, 10), 10, 10, 3))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	// Fewer than 3 bands returns nil, nil.
	regions, err = d.Detect(context.Background(), "", imagor.NewBlobFromMemory(make([]byte, 100), 10, 10, 1))
	assert.NoError(t, err)
	assert.Empty(t, regions)

	// Detect after Shutdown returns ErrNotStarted.
	require.NoError(t, d.Shutdown(context.Background()))
	_, err = d.Detect(context.Background(), "", makeSolidBlob(64, 64, 3))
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

	blob := loadJPEGMemoryBlob(t, "testdata/people.jpg")

	// Empty imagePath skips cache.
	_, err := d.Detect(context.Background(), "", blob)
	require.NoError(t, err)
	_, ok := d.cache.Get("")
	assert.False(t, ok)

	// Named imagePath populates cache.
	r1, err := d.Detect(context.Background(), "people.jpg", blob)
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(r1), 2)

	// Mutating returned slice must not corrupt cached entry.
	// Passing a solid blob proves the second call returns the cached faces rather than re-running inference.
	origLeft := r1[0].Left
	r1[0].Left = 0.999
	r2, err := d.Detect(context.Background(), "people.jpg", makeSolidBlob(64, 64, 3))
	require.NoError(t, err)
	require.Equal(t, len(r1), len(r2))
	assert.Equal(t, origLeft, r2[0].Left)

	// Debug log entries emitted.
	entries := logs.FilterMessage("onnx detect").All()
	require.GreaterOrEqual(t, len(entries), 3)
	fields := entries[0].ContextMap()
	assert.Contains(t, fields, "width")
	assert.Contains(t, fields, "height")
	assert.Contains(t, fields, "regions")
	assert.Contains(t, fields, "took")

	// Concurrent Detect calls under -race.
	var wg sync.WaitGroup
	errs := make(chan error, 6)
	small := makeSolidBlob(64, 64, 3)
	for range 6 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := d.Detect(context.Background(), "concurrent.jpg", small)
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

	_, err := d.Detect(context.Background(), "ttl.jpg", makeSolidBlob(64, 64, 3))
	require.NoError(t, err)

	_, ok := d.cache.Get("ttl.jpg")
	assert.True(t, ok, "entry should exist immediately after Detect")

	time.Sleep(2 * ttl)
	_, ok = d.cache.Get("ttl.jpg")
	assert.False(t, ok, "entry should expire after TTL")
}

func TestSanitizeRegions(t *testing.T) {
	in := []imagor.DetectorRegion{
		{Left: -0.2, Top: 0.1, Right: 1.5, Bottom: 0.9, Score: 0.8, Name: "face"},
		{Left: math.NaN(), Top: 0.1, Right: 0.5, Bottom: 0.5, Score: 0.9, Name: "face"},
		{Left: 0.5, Top: 0.1, Right: 0.5, Bottom: 0.5, Score: 0.9, Name: "face"},
		{Left: 0.1, Top: 0.2, Right: 0.3, Bottom: 0.4, Score: math.Inf(1), Name: "face"},
	}
	out := sanitizeRegions(in)
	require.Len(t, out, 2)
	assert.Equal(t, 0.0, out[0].Left)
	assert.Equal(t, 1.0, out[0].Right)
	assert.Equal(t, 0.0, out[1].Score)
}
