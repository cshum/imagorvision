package imagoronnx

import (
	"testing"
	"time"

	"github.com/cshum/imagor"
	"github.com/cshum/imagor/config"
	"github.com/cshum/imagor/config/vipsconfig"
	"github.com/cshum/imagor/processor/vipsprocessor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestConfig(t *testing.T) {
	t.Run("disabled by default", func(t *testing.T) {
		srv := config.CreateServer([]string{}, vipsconfig.WithVips, WithONNX)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		assert.Empty(t, proc.Detectors)
	})

	t.Run("face detector defaults", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-onnx-face-detector",
		}, vipsconfig.WithVips, WithONNX)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		d, ok := proc.Detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "", d.modelPath)
		assert.NotEmpty(t, d.modelBytes)
		assert.Equal(t, 1, d.intraOpThreads)
		assert.Equal(t, 0, d.cacheSize)
		assert.Equal(t, time.Duration(0), d.cacheTTL)

		m, ok := d.model.(*YuNetModel)
		require.True(t, ok)
		assert.Equal(t, 0.6, m.scoreThreshold)
		assert.Equal(t, 0.3, m.iouThreshold)
	})

	t.Run("face model flag enables face detector automatically", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-onnx-face-model", "/models/custom_yunet.onnx",
		}, vipsconfig.WithVips, WithONNX)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		d, ok := proc.Detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/custom_yunet.onnx", d.modelPath)
		assert.Nil(t, d.modelBytes)
		_, ok = d.model.(*YuNetModel)
		assert.True(t, ok)
	})

	t.Run("face and object flags wired", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-onnx-face-detector",
			"-onnx-face-model", "/models/custom_yunet.onnx",
			"-onnx-face-score-threshold", "0.75",
			"-onnx-face-iou-threshold", "0.25",
			"-onnx-object-model", "/models/dfine.onnx",
			"-onnx-object-labels", "/models/labels.txt",
			"-onnx-object-input-size", "512",
			"-onnx-object-score-threshold", "0.45",
			"-onnx-object-classes", "person,car",
			"-onnx-threads", "2",
			"-onnx-cache-size", "250",
			"-onnx-cache-ttl", "30m",
		}, vipsconfig.WithVips, WithONNX)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 2)

		faceDet, ok := proc.Detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/custom_yunet.onnx", faceDet.modelPath)
		assert.Nil(t, faceDet.modelBytes)
		assert.Equal(t, 2, faceDet.intraOpThreads)
		assert.Equal(t, 250, faceDet.cacheSize)
		assert.Equal(t, 30*time.Minute, faceDet.cacheTTL)
		faceModel := faceDet.model.(*YuNetModel)
		assert.Equal(t, 0.75, faceModel.scoreThreshold)
		assert.Equal(t, 0.25, faceModel.iouThreshold)

		objDet, ok := proc.Detectors[1].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/dfine.onnx", objDet.modelPath)
		assert.Equal(t, 2, objDet.intraOpThreads)
		assert.Equal(t, 250, objDet.cacheSize)
		assert.Equal(t, 30*time.Minute, objDet.cacheTTL)
		objModel := objDet.model.(*RTDETRModel)
		assert.Equal(t, "/models/labels.txt", objModel.labelsFile)
		assert.Equal(t, 512, objModel.inputSize)
		assert.True(t, objModel.inputSizeConfigured)
		assert.Equal(t, 0.45, objModel.scoreThreshold)
		assert.Contains(t, objModel.classes, "person")
		assert.Contains(t, objModel.classes, "car")
		assert.Len(t, objModel.classes, 2)
	})

	t.Run("object model omits explicit input size by default for static shape auto-adoption", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-onnx-object-model", "/models/dfine.onnx",
		}, vipsconfig.WithVips, WithONNX)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		objDet := proc.Detectors[0].(*Detector)
		objModel := objDet.model.(*RTDETRModel)
		assert.Equal(t, 640, objModel.inputSize)
		assert.False(t, objModel.inputSizeConfigured)
	})
}
