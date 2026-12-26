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
		assert.Nil(t, d.modelBytes)
		assert.Equal(t, 1, d.intraOpThreads)
		assert.Equal(t, 0, d.cacheSize)
		assert.Equal(t, time.Duration(0), d.cacheTTL)

		m, ok := d.model.(*YuNetModel)
		require.True(t, ok)
		assert.Equal(t, 0.6, m.scoreThreshold)
		assert.Equal(t, 0.3, m.iouThreshold)

		require.NoError(t, d.Startup(context.Background()))
		require.NoError(t, d.Shutdown(context.Background()))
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
		objModel, ok := objDet.model.(*ObjectModel)
		require.True(t, ok)
		assert.Equal(t, ObjectAuto, objModel.objectType)
		assert.Equal(t, "/models/labels.txt", objModel.labelsFile)
		assert.Equal(t, 512, objModel.inputSize)
		assert.True(t, objModel.inputSizeConfigured)
		assert.True(t, objModel.scoreThresholdSet)
		assert.Equal(t, 0.45, objModel.scoreThreshold)
		assert.Equal(t, 0.35, objModel.iouThreshold)
		assert.Contains(t, objModel.classes, "person")
		assert.Contains(t, objModel.classes, "car")
		assert.Len(t, objModel.classes, 2)
	})

	t.Run("object model defaults auto-select input size and per-architecture score threshold", func(t *testing.T) {
		srv := config.CreateServer([]string{
			"-vision-object-model", "/models/dfine.onnx",
		}, vipsconfig.WithVips, WithVision)
		app := srv.App.(*imagor.Imagor)
		proc := app.Processors[0].(*vipsprocessor.Processor)
		require.Len(t, proc.Detectors, 1)

		objDet := proc.Detectors[0].(*Detector)
		objModel := objDet.model.(*ObjectModel)
		assert.Equal(t, 640, objModel.inputSize)
		assert.False(t, objModel.inputSizeConfigured)
		assert.False(t, objModel.scoreThresholdSet)
		assert.Equal(t, 0.25, objModel.effectiveScoreThreshold())
		assert.Equal(t, 0.45, objModel.iouThreshold)

		require.NoError(t, objModel.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, 640, 640}, {1, 2}},
			OutputNames: []string{"labels", "boxes", "scores"},
		}))
		assert.Equal(t, 0.5, objModel.effectiveScoreThreshold())
	})

	t.Run("explicit object types select the matching ObjectType", func(t *testing.T) {
		cases := []struct {
			flagVal  string
			wantType ObjectType
		}{
			{flagVal: "auto", wantType: ObjectAuto},
			{flagVal: "rtdetr", wantType: ObjectRTDETR},
			{flagVal: "dfine", wantType: ObjectRTDETR},
			{flagVal: "yolox", wantType: ObjectYOLOX},
			{flagVal: "yolov8", wantType: ObjectYOLOv8},
			{flagVal: "yolov9", wantType: ObjectYOLOv8},
			{flagVal: "yolo11", wantType: ObjectYOLOv8},
			{flagVal: "yolo12", wantType: ObjectYOLOv8},
			{flagVal: "yolov5", wantType: ObjectYOLOv5},
			{flagVal: "yolov10", wantType: ObjectYOLOv10},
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
				objModel, ok := objDet.model.(*ObjectModel)
				require.True(t, ok)
				assert.Equal(t, tc.wantType, objModel.objectType)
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
