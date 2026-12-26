package imagorvision

import (
	"bytes"
	"context"
	"encoding/json"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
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

func TestIntegrationImagorPipeline(t *testing.T) {
	detector := NewYuNetDetector(WithThreads(1))
	proc := vipsprocessor.NewProcessor(vipsprocessor.WithDetector(detector))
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
}
