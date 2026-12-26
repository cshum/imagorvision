package imagorvision

import (
	"context"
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
		srv := config.CreateServer([]string{}, vipsconfig.WithVips, WithVision)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		assert.Empty(t, proc.Detectors)
	})

	t.Run("face detector defaults", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-vision-face-detector",
		}, vipsconfig.WithVips, WithVision)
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
			"-vision-face-model", "/models/custom_yunet.onnx",
		}, vipsconfig.WithVips, WithVision)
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
			"-vision-face-detector",
			"-vision-face-model", "/models/custom_yunet.onnx",
			"-vision-face-score-threshold", "0.75",
			"-vision-face-iou-threshold", "0.25",
			"-vision-object-model", "/models/dfine.onnx",
			"-vision-object-labels", "/models/labels.txt",
			"-vision-object-input-size", "512",
			"-vision-object-score-threshold", "0.45",
			"-vision-object-iou-threshold", "0.35",
			"-vision-object-classes", "person,car",
			"-vision-threads", "2",
			"-vision-cache-size", "250",
			"-vision-cache-ttl", "30m",
		}, vipsconfig.WithVips, WithVision)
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
		autoModel, ok := objDet.model.(*AutoObjectModel)
		require.True(t, ok)
		assert.Equal(t, "/models/labels.txt", autoModel.rtdetr.labelsFile)
		assert.Equal(t, 512, autoModel.rtdetr.inputSize)
		assert.True(t, autoModel.rtdetr.inputSizeConfigured)
		assert.Equal(t, 0.45, autoModel.rtdetr.scoreThreshold)
		assert.Contains(t, autoModel.rtdetr.classes, "person")
		assert.Contains(t, autoModel.rtdetr.classes, "car")
		assert.Len(t, autoModel.rtdetr.classes, 2)

		assert.Equal(t, YOLOAuto, autoModel.yolo.yoloType)
		assert.Equal(t, "/models/labels.txt", autoModel.yolo.labelsFile)
		assert.Equal(t, 512, autoModel.yolo.inputSize)
		assert.True(t, autoModel.yolo.inputSizeConfigured)
		assert.Equal(t, 0.45, autoModel.yolo.scoreThreshold)
		assert.Equal(t, 0.35, autoModel.yolo.iouThreshold)
		assert.Contains(t, autoModel.yolo.classes, "person")
		assert.Contains(t, autoModel.yolo.classes, "car")
		assert.Len(t, autoModel.yolo.classes, 2)
	})

	t.Run("object model omits explicit input size by default for static shape auto-adoption", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-vision-object-model", "/models/dfine.onnx",
		}, vipsconfig.WithVips, WithVision)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		objDet := proc.Detectors[0].(*Detector)
		autoModel := objDet.model.(*AutoObjectModel)
		assert.Equal(t, 640, autoModel.rtdetr.inputSize)
		assert.False(t, autoModel.rtdetr.inputSizeConfigured)
		assert.Equal(t, 0.5, autoModel.rtdetr.scoreThreshold)
		assert.Equal(t, 640, autoModel.yolo.inputSize)
		assert.False(t, autoModel.yolo.inputSizeConfigured)
		assert.Equal(t, 0.5, autoModel.yolo.scoreThreshold)
		assert.Equal(t, 0.45, autoModel.yolo.iouThreshold)
	})

	t.Run("explicit object types select the matching model adapter", func(t *testing.T) {
		cases := []struct {
			flagVal  string
			wantYOLO *YOLOType
		}{
			{flagVal: "rtdetr"},
			{flagVal: "dfine"},
			{flagVal: "yolox", wantYOLO: ptrYOLOType(YOLOX)},
			{flagVal: "yolov8", wantYOLO: ptrYOLOType(YOLOv8)},
			{flagVal: "yolov9", wantYOLO: ptrYOLOType(YOLOv8)},
			{flagVal: "yolo11", wantYOLO: ptrYOLOType(YOLOv8)},
			{flagVal: "yolo12", wantYOLO: ptrYOLOType(YOLOv8)},
			{flagVal: "yolov5", wantYOLO: ptrYOLOType(YOLOv5)},
			{flagVal: "yolov10", wantYOLO: ptrYOLOType(YOLOv10)},
		}

		for _, tc := range cases {
			t.Run(tc.flagVal, func(t *testing.T) {
				srv := config.CreateServer([]string{
					"-vision-object-model", "/models/model.onnx",
					"-vision-object-type", tc.flagVal,
				}, vipsconfig.WithVips, WithVision)
				app := srv.App.(*imagor.Imagor)
				proc := app.Processors[0].(*vipsprocessor.Processor)
				require.Len(t, proc.Detectors, 1)
				objDet := proc.Detectors[0].(*Detector)

				if tc.wantYOLO == nil {
					_, ok := objDet.model.(*RTDETRModel)
					assert.True(t, ok)
				} else {
					ym, ok := objDet.model.(*YOLOModel)
					require.True(t, ok)
					assert.Equal(t, *tc.wantYOLO, ym.yoloType)
				}
			})
		}
	})

	t.Run("unknown object type fails fast at Startup before opening model file", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-vision-object-model", "/nonexistent/does-not-exist.onnx",
			"-vision-object-type", "bogus",
		}, vipsconfig.WithVips, WithVision)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		err := proc.Detectors[0].Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "-vision-object-type")
		assert.Contains(t, err.Error(), "bogus")
		assert.Contains(t, err.Error(), "yolox")
		assert.Contains(t, err.Error(), "yolo12")
		assert.Contains(t, err.Error(), "rtdetr")
	})
}

func ptrYOLOType(t YOLOType) *YOLOType {
	return &t
}
