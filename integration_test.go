package imagorvision

import (
	"bytes"
	"context"
	"encoding/json"
	"image/jpeg"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"github.com/cshum/imagor"
	"github.com/cshum/imagor/processor/vipsprocessor"
	"github.com/cshum/imagor/storage/filestorage"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
)

func testDataDir() string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "testdata")
}

type recordingAnnotator struct {
	*Annotator
	mu        sync.Mutex
	lastW     int
	lastH     int
	lastOrigW int
	lastOrigH int
}

func (r *recordingAnnotator) Annotate(ctx context.Context, imagePath string, blob *imagor.Blob, args string) (any, error) {
	if blob != nil {
		_, w, h, _, ok := blob.Memory()
		origW, origH, origOK := blob.OriginalSize()
		r.mu.Lock()
		if ok {
			r.lastW, r.lastH = w, h
		}
		if origOK {
			r.lastOrigW, r.lastOrigH = origW, origH
		}
		r.mu.Unlock()
	}
	return r.Annotator.Annotate(ctx, imagePath, blob, args)
}

func (r *recordingAnnotator) lastSizes() (w, h, origW, origH int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.lastW, r.lastH, r.lastOrigW, r.lastOrigH
}

func TestIntegrationImagorPipeline(t *testing.T) {
	embedBytes := buildTestPoolONNX("pixel_values", 16, "image_embeds", false)
	classifyBytes := buildTestPoolONNX("pixel_values", 16, "logits", false)

	detector := NewYuNetDetector(WithThreads(1))
	embedAnnotator := &recordingAnnotator{
		Annotator: NewEmbedAnnotator("", WithModelBytes(embedBytes), WithThreads(1)),
	}
	classifyAnnotator := &recordingAnnotator{
		Annotator: NewAnnotator(
			"classify",
			NewClassifyModel(WithClassifyLabels([]string{"red", "green", "blue"})),
			WithModelBytes(classifyBytes),
			WithThreads(1),
		),
	}
	fullresAnnotator := &recordingAnnotator{
		Annotator: NewAnnotator(
			"fullres",
			&countingAnnotatorModel{inner: NewEmbedModel()},
			WithModelBytes(embedBytes),
			WithThreads(1),
		),
	}

	proc := vipsprocessor.NewProcessor(
		vipsprocessor.WithDetector(detector),
		vipsprocessor.WithMetadataAnnotators(embedAnnotator, classifyAnnotator, fullresAnnotator),
	)
	app := imagor.New(
		imagor.WithLoaders(filestorage.New(testDataDir())),
		imagor.WithProcessors(proc),
		imagor.WithUnsafe(true),
		imagor.WithLogger(zap.NewNop()),
	)
	require.NoError(t, app.Startup(context.Background()))
	t.Cleanup(func() {
		assert.NoError(t, app.Shutdown(context.Background()))
	})

	imagePaths := []string{
		"500x250/smart/people.jpg",
		"500x250/smart/filters:draw_detections()/people.jpg",
		"500x250/smart/filters:redact()/people.jpg",
		"500x250/smart/filters:redact_oval()/people.jpg",
	}
	for _, p := range imagePaths {
		t.Run(p, func(t *testing.T) {
			w := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodGet, "/unsafe/"+p, nil)
			app.ServeHTTP(w, req)

			require.Equal(t, http.StatusOK, w.Code)
			cfg, err := jpeg.DecodeConfig(bytes.NewReader(w.Body.Bytes()))
			require.NoError(t, err, "response must be a valid JPEG")
			assert.Equal(t, 500, cfg.Width)
			assert.Equal(t, 250, cfg.Height)
		})
	}

	t.Run("meta/smart/people.jpg", func(t *testing.T) {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/unsafe/meta/smart/people.jpg", nil)
		app.ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code)

		var meta struct {
			Width           int `json:"width"`
			Height          int `json:"height"`
			DetectedRegions []struct {
				Left   int     `json:"left"`
				Top    int     `json:"top"`
				Right  int     `json:"right"`
				Bottom int     `json:"bottom"`
				Score  float64 `json:"score"`
				Name   string  `json:"name"`
			} `json:"detected_regions"`
		}
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &meta))
		t.Logf("meta response: %dx%d regions=%+v", meta.Width, meta.Height, meta.DetectedRegions)
		require.GreaterOrEqual(t, len(meta.DetectedRegions), 2, "expected at least 2 detected faces in meta response")
		for _, r := range meta.DetectedRegions {
			assert.Equal(t, "face", r.Name)
			assert.GreaterOrEqual(t, r.Score, 0.6)
			assert.GreaterOrEqual(t, r.Left, 0)
			assert.GreaterOrEqual(t, r.Top, 0)
			assert.LessOrEqual(t, r.Right, meta.Width)
			assert.LessOrEqual(t, r.Bottom, meta.Height)
			assert.Greater(t, r.Right, r.Left)
			assert.Greater(t, r.Bottom, r.Top)
		}
	})

	t.Run("meta/filters:embed():classify(2)/people.jpg", func(t *testing.T) {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/unsafe/meta/filters:embed():classify(2)/people.jpg", nil)
		app.ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code, w.Body.String())

		var meta struct {
			Width       int `json:"width"`
			Height      int `json:"height"`
			Annotations struct {
				Embed    *EmbedResult         `json:"embed"`
				Classify []ClassifyPrediction `json:"classify"`
			} `json:"annotations"`
			Filters []struct {
				Name      string `json:"name"`
				Processed bool   `json:"processed"`
			} `json:"filters"`
		}
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &meta))
		assert.Equal(t, 2000, meta.Width)
		assert.Equal(t, 2950, meta.Height)

		assert.Equal(t, 48, embedAnnotator.MaxSide())
		assert.Equal(t, 48, classifyAnnotator.MaxSide())

		for _, rec := range []*recordingAnnotator{embedAnnotator, classifyAnnotator} {
			gotW, gotH, origW, origH := rec.lastSizes()
			assert.Equal(t, 48, max(gotW, gotH), "annotator=%s got=%dx%d", rec.Name(), gotW, gotH)
			assert.Positive(t, gotW)
			assert.Positive(t, gotH)
			assert.Equal(t, meta.Width, origW, "annotator=%s", rec.Name())
			assert.Equal(t, meta.Height, origH, "annotator=%s", rec.Name())
		}

		require.NotNil(t, meta.Annotations.Embed)
		assert.Equal(t, 3, meta.Annotations.Embed.Dimensions)
		require.Len(t, meta.Annotations.Embed.Values, 3)
		var normSq float64
		for _, v := range meta.Annotations.Embed.Values {
			normSq += float64(v) * float64(v)
		}
		assert.InDelta(t, 1.0, math.Sqrt(normSq), 1e-4)

		require.Len(t, meta.Annotations.Classify, 2)
		assert.GreaterOrEqual(t, meta.Annotations.Classify[0].Score, meta.Annotations.Classify[1].Score)
		assert.LessOrEqual(t, meta.Annotations.Classify[0].Score+meta.Annotations.Classify[1].Score, 1.0002)
		for _, p := range meta.Annotations.Classify {
			assert.Contains(t, []string{"red", "green", "blue"}, p.Name)
		}

		require.Len(t, meta.Filters, 2)
		assert.Equal(t, "embed", meta.Filters[0].Name)
		assert.True(t, meta.Filters[0].Processed)
		assert.Equal(t, "classify", meta.Filters[1].Name)
		assert.True(t, meta.Filters[1].Processed)
	})

	t.Run("meta/filters:embed():fullres()/people.jpg passes full resolution when any annotator is uncapped", func(t *testing.T) {
		assert.Equal(t, 48, embedAnnotator.MaxSide())
		assert.Equal(t, 0, fullresAnnotator.MaxSide())

		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/unsafe/meta/filters:embed():fullres()/people.jpg", nil)
		app.ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code, w.Body.String())

		var meta struct {
			Width       int `json:"width"`
			Height      int `json:"height"`
			Annotations struct {
				Embed   *EmbedResult `json:"embed"`
				Fullres *EmbedResult `json:"fullres"`
			} `json:"annotations"`
		}
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &meta))
		assert.Equal(t, 2000, meta.Width)
		assert.Equal(t, 2950, meta.Height)
		require.NotNil(t, meta.Annotations.Embed)
		require.NotNil(t, meta.Annotations.Fullres)

		for _, rec := range []*recordingAnnotator{embedAnnotator, fullresAnnotator} {
			gotW, gotH, origW, origH := rec.lastSizes()
			assert.Equal(t, 2000, gotW, "annotator=%s", rec.Name())
			assert.Equal(t, 2950, gotH, "annotator=%s", rec.Name())
			assert.Equal(t, 2000, origW, "annotator=%s", rec.Name())
			assert.Equal(t, 2950, origH, "annotator=%s", rec.Name())
		}
	})

	t.Run("invalid annotator args return HTTP 400", func(t *testing.T) {
		for _, path := range []string{
			"/unsafe/meta/filters:classify(0)/people.jpg",
			"/unsafe/meta/filters:embed(bad)/people.jpg",
		} {
			w := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodGet, path, nil)
			app.ServeHTTP(w, req)
			assert.Equal(t, http.StatusBadRequest, w.Code, "path=%s body=%s", path, w.Body.String())
		}
	})

	t.Run("meta/smart/filters:embed()/people.jpg returns both detected_regions and annotations.embed", func(t *testing.T) {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/unsafe/meta/smart/filters:embed()/people.jpg", nil)
		app.ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code, w.Body.String())

		var meta struct {
			DetectedRegions []struct {
				Name string `json:"name"`
			} `json:"detected_regions"`
			Annotations struct {
				Embed *EmbedResult `json:"embed"`
			} `json:"annotations"`
		}
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &meta))
		require.GreaterOrEqual(t, len(meta.DetectedRegions), 2)
		require.NotNil(t, meta.Annotations.Embed)
		assert.Equal(t, 3, meta.Annotations.Embed.Dimensions)
	})

	t.Run("plain meta/people.jpg does not run annotators", func(t *testing.T) {
		w := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodGet, "/unsafe/meta/people.jpg", nil)
		app.ServeHTTP(w, req)

		require.Equal(t, http.StatusOK, w.Code, w.Body.String())

		var meta struct {
			Annotations map[string]any `json:"annotations"`
		}
		require.NoError(t, json.Unmarshal(w.Body.Bytes(), &meta))
		assert.Empty(t, meta.Annotations)
	})
}
