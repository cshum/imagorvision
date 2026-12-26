package imagorvision

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/cshum/imagor"
	"github.com/cshum/imagor/config"
	"github.com/cshum/imagor/config/vipsconfig"
	"github.com/cshum/imagor/processor/vipsprocessor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testVisionProcessor(t *testing.T, args ...string) *vipsprocessor.Processor {
	t.Helper()
	hasConfig := false
	for _, arg := range args {
		if arg == "-config" || strings.HasPrefix(arg, "-config=") || arg == "--config" || strings.HasPrefix(arg, "--config=") {
			hasConfig = true
			break
		}
	}
	fullArgs := args
	if !hasConfig {
		fullArgs = append([]string{"-config", filepath.Join(t.TempDir(), "nonexistent.env")}, args...)
	}
	srv := config.CreateServer(fullArgs, vipsconfig.WithVips, WithVision)
	app := srv.App.(*imagor.Imagor)
	return app.Processors[0].(*vipsprocessor.Processor)
}

func testVisionDetectors(t *testing.T, args ...string) []imagor.Detector {
	t.Helper()
	return testVisionProcessor(t, args...).Detectors
}

func TestConfig(t *testing.T) {
	for _, key := range []string{
		"VISION_DISABLE_FACE_DETECTOR",
		"VISION_FACE_MODEL",
		"VISION_FACE_SCORE_THRESHOLD",
		"VISION_FACE_IOU_THRESHOLD",
		"VISION_OBJECT_MODEL",
		"VISION_OBJECT_TYPE",
		"VISION_OBJECT_LABELS",
		"VISION_OBJECT_INPUT_SIZE",
		"VISION_OBJECT_SCORE_THRESHOLD",
		"VISION_OBJECT_IOU_THRESHOLD",
		"VISION_OBJECT_CLASSES",
		"VISION_EMBED_MODEL",
		"VISION_EMBED_INPUT_SIZE",
		"VISION_EMBED_PREPROCESS",
		"VISION_EMBED_OUTPUT",
		"VISION_EMBED_DISABLE_NORMALIZE",
		"VISION_CLASSIFY_MODEL",
		"VISION_CLASSIFY_LABELS",
		"VISION_CLASSIFY_INPUT_SIZE",
		"VISION_CLASSIFY_PREPROCESS",
		"VISION_CLASSIFY_OUTPUT",
		"VISION_CLASSIFY_ACTIVATION",
		"VISION_CLASSIFY_TOP_K",
		"VISION_CLASSIFY_SCORE_THRESHOLD",
		"VISION_THREADS",
		"VISION_CACHE_SIZE",
		"VISION_CACHE_TTL",
	} {
		t.Setenv(key, "")
	}

	t.Run("face detector enabled by default", func(t *testing.T) {
		detectors := testVisionDetectors(t)
		require.Len(t, detectors, 1)

		d, ok := detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "", d.runner.modelPath)
		assert.Nil(t, d.runner.modelBytes)
		assert.Equal(t, 1, d.runner.intraOpThreads)
		assert.Equal(t, 0, d.runner.cacheSize)
		assert.Equal(t, time.Duration(0), d.runner.cacheTTL)

		m, ok := d.model.(*YuNetModel)
		require.True(t, ok)
		assert.Equal(t, 0.6, m.scoreThreshold)
		assert.Equal(t, 0.3, m.iouThreshold)

		require.NoError(t, d.Startup(context.Background()))
		require.NoError(t, d.Shutdown(context.Background()))
	})

	t.Run("face model flag overrides embedded YuNet by default", func(t *testing.T) {
		detectors := testVisionDetectors(t, "-vision-face-model", "/models/custom_yunet.onnx")
		require.Len(t, detectors, 1)

		d, ok := detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/custom_yunet.onnx", d.runner.modelPath)
		assert.Nil(t, d.runner.modelBytes)
		_, ok = d.model.(*YuNetModel)
		assert.True(t, ok)
	})

	t.Run("object model registers both face and object detectors by default", func(t *testing.T) {
		detectors := testVisionDetectors(t, "-vision-object-model", "/models/dfine.onnx")
		require.Len(t, detectors, 2)

		faceDet, ok := detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "", faceDet.runner.modelPath)
		_, ok = faceDet.model.(*YuNetModel)
		assert.True(t, ok)

		objDet, ok := detectors[1].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/dfine.onnx", objDet.runner.modelPath)
		_, ok = objDet.model.(*ObjectModel)
		assert.True(t, ok)
	})

	t.Run("face detector opt-out and precedence", func(t *testing.T) {
		cases := []struct {
			name       string
			args       []string
			env        string
			configFile string
			wantFace   bool
		}{
			{
				name: "CLI bare -vision-disable-face-detector disables face detection",
				args: []string{"-vision-disable-face-detector"},
			},
			{
				name: "CLI -vision-disable-face-detector=true disables face detection",
				args: []string{"-vision-disable-face-detector=true"},
			},
			{
				name: "CLI -vision-disable-face-detector=1 disables face detection",
				args: []string{"-vision-disable-face-detector=1"},
			},
			{
				name: "CLI -vision-disable-face-detector ignores -vision-face-model",
				args: []string{"-vision-disable-face-detector", "-vision-face-model", "/models/custom.onnx"},
			},
			{
				name: "env VISION_DISABLE_FACE_DETECTOR=1 disables face detection",
				env:  "1",
			},
			{
				name: "env VISION_DISABLE_FACE_DETECTOR=true disables face detection",
				env:  "true",
			},
			{
				name:     "CLI -vision-disable-face-detector=false overrides env VISION_DISABLE_FACE_DETECTOR=1",
				args:     []string{"-vision-disable-face-detector=false"},
				env:      "1",
				wantFace: true,
			},
			{
				name: "CLI -vision-disable-face-detector overrides env VISION_DISABLE_FACE_DETECTOR=0",
				args: []string{"-vision-disable-face-detector"},
				env:  "0",
			},
			{
				name:       ".env VISION_DISABLE_FACE_DETECTOR=1 disables face detection",
				configFile: "VISION_DISABLE_FACE_DETECTOR=1\n",
			},
			{
				name:       "env VISION_DISABLE_FACE_DETECTOR=0 overrides .env VISION_DISABLE_FACE_DETECTOR=1",
				configFile: "VISION_DISABLE_FACE_DETECTOR=1\n",
				env:        "0",
				wantFace:   true,
			},
			{
				name:       "CLI -vision-disable-face-detector=false overrides .env VISION_DISABLE_FACE_DETECTOR=1",
				args:       []string{"-vision-disable-face-detector=false"},
				configFile: "VISION_DISABLE_FACE_DETECTOR=1\n",
				wantFace:   true,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if tc.env != "" {
					t.Setenv("VISION_DISABLE_FACE_DETECTOR", tc.env)
				}
				args := append([]string(nil), tc.args...)
				if tc.configFile != "" {
					cfgPath := filepath.Join(t.TempDir(), ".env")
					require.NoError(t, os.WriteFile(cfgPath, []byte(tc.configFile), 0o600))
					args = append(args, "-config", cfgPath)
				}

				detectors := testVisionDetectors(t, args...)
				if !tc.wantFace {
					assert.Empty(t, detectors)
					return
				}
				require.Len(t, detectors, 1)
				d, ok := detectors[0].(*Detector)
				require.True(t, ok)
				_, ok = d.model.(*YuNetModel)
				assert.True(t, ok)
			})
		}
	})

	t.Run("face and object flags wired", func(t *testing.T) {
		detectors := testVisionDetectors(t,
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
		)
		require.Len(t, detectors, 2)

		faceDet, ok := detectors[0].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/custom_yunet.onnx", faceDet.runner.modelPath)
		assert.Nil(t, faceDet.runner.modelBytes)
		assert.Equal(t, 2, faceDet.runner.intraOpThreads)
		assert.Equal(t, 250, faceDet.runner.cacheSize)
		assert.Equal(t, 30*time.Minute, faceDet.runner.cacheTTL)
		faceModel := faceDet.model.(*YuNetModel)
		assert.Equal(t, 0.75, faceModel.scoreThreshold)
		assert.Equal(t, 0.25, faceModel.iouThreshold)

		objDet, ok := detectors[1].(*Detector)
		require.True(t, ok)
		assert.Equal(t, "/models/dfine.onnx", objDet.runner.modelPath)
		assert.Equal(t, 2, objDet.runner.intraOpThreads)
		assert.Equal(t, 250, objDet.runner.cacheSize)
		assert.Equal(t, 30*time.Minute, objDet.runner.cacheTTL)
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
		detectors := testVisionDetectors(t,
			"-vision-disable-face-detector",
			"-vision-object-model", "/models/dfine.onnx",
		)
		require.Len(t, detectors, 1)

		objDet := detectors[0].(*Detector)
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
				detectors := testVisionDetectors(t,
					"-vision-disable-face-detector",
					"-vision-object-model", "/models/model.onnx",
					"-vision-object-type", tc.flagVal,
				)
				require.Len(t, detectors, 1)
				objDet := detectors[0].(*Detector)
				objModel, ok := objDet.model.(*ObjectModel)
				require.True(t, ok)
				assert.Equal(t, tc.wantType, objModel.objectType)
			})
		}
	})

	t.Run("unknown object type fails fast at Startup before opening model file", func(t *testing.T) {
		detectors := testVisionDetectors(t,
			"-vision-disable-face-detector",
			"-vision-object-model", "/nonexistent/does-not-exist.onnx",
			"-vision-object-type", "bogus",
		)
		require.Len(t, detectors, 1)

		err := detectors[0].Startup(context.Background())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "-vision-object-type")
		assert.Contains(t, err.Error(), "bogus")
		assert.Contains(t, err.Error(), "yolox")
		assert.Contains(t, err.Error(), "yolo12")
		assert.Contains(t, err.Error(), "rtdetr")
	})

	t.Run("annotators disabled by default", func(t *testing.T) {
		proc := testVisionProcessor(t)
		assert.Len(t, proc.Detectors, 1)
		assert.Empty(t, proc.Annotators)
	})

	t.Run("embed and classify annotators wired alongside detectors", func(t *testing.T) {
		proc := testVisionProcessor(t,
			"-vision-object-model", "/models/dfine.onnx",
			"-vision-embed-model", "/models/clip_vision.onnx",
			"-vision-embed-input-size", "384",
			"-vision-embed-preprocess", "siglip",
			"-vision-embed-output", "pooler_output",
			"-vision-embed-disable-normalize",
			"-vision-classify-model", "/models/mobilenet.onnx",
			"-vision-classify-labels", "/models/imagenet.txt",
			"-vision-classify-input-size", "256",
			"-vision-classify-preprocess", "imagenet",
			"-vision-classify-output", "probs",
			"-vision-classify-activation", "sigmoid",
			"-vision-classify-top-k", "10",
			"-vision-classify-score-threshold", "0.2",
			"-vision-threads", "3",
			"-vision-cache-size", "128",
			"-vision-cache-ttl", "15m",
		)
		require.Len(t, proc.Detectors, 2)
		require.Len(t, proc.Annotators, 2)

		embedAnn, ok := proc.Annotators[0].(*Annotator)
		require.True(t, ok)
		assert.Equal(t, "embed", embedAnn.Name())
		assert.Equal(t, "/models/clip_vision.onnx", embedAnn.runner.modelPath)
		assert.Equal(t, 3, embedAnn.runner.intraOpThreads)
		assert.Equal(t, 128, embedAnn.runner.cacheSize)
		assert.Equal(t, 15*time.Minute, embedAnn.runner.cacheTTL)
		embedModel, ok := embedAnn.model.(*EmbedModel)
		require.True(t, ok)
		assert.Equal(t, 384, embedModel.inputSize)
		assert.True(t, embedModel.inputSizeConfigured)
		assert.Equal(t, PreprocessSigLIP, embedModel.preprocess)
		assert.Equal(t, "pooler_output", embedModel.configuredOutputName)
		assert.False(t, embedModel.normalize)

		classifyAnn, ok := proc.Annotators[1].(*Annotator)
		require.True(t, ok)
		assert.Equal(t, "classify", classifyAnn.Name())
		assert.Equal(t, "/models/mobilenet.onnx", classifyAnn.runner.modelPath)
		assert.Equal(t, 3, classifyAnn.runner.intraOpThreads)
		assert.Equal(t, 128, classifyAnn.runner.cacheSize)
		assert.Equal(t, 15*time.Minute, classifyAnn.runner.cacheTTL)
		classifyModel, ok := classifyAnn.model.(*ClassifyModel)
		require.True(t, ok)
		assert.Equal(t, "/models/imagenet.txt", classifyModel.labelsFile)
		assert.Equal(t, 256, classifyModel.inputSize)
		assert.True(t, classifyModel.inputSizeConfigured)
		assert.Equal(t, PreprocessImageNet, classifyModel.preprocess)
		assert.Equal(t, "probs", classifyModel.configuredOutputName)
		assert.Equal(t, ActivationSigmoid, classifyModel.activation)
		assert.Equal(t, 10, classifyModel.topK)
		assert.True(t, classifyModel.scoreThresholdSet)
		assert.Equal(t, 0.2, classifyModel.scoreThreshold)
	})

	t.Run("embed and classify env vars wired with defaults", func(t *testing.T) {
		t.Setenv("VISION_EMBED_MODEL", "/models/embed.onnx")
		t.Setenv("VISION_CLASSIFY_MODEL", "/models/classify.onnx")
		t.Setenv("VISION_CLASSIFY_OUTPUT", "custom_logits")

		proc := testVisionProcessor(t, "-vision-disable-face-detector")
		assert.Empty(t, proc.Detectors)
		require.Len(t, proc.Annotators, 2)

		embedModel := proc.Annotators[0].(*Annotator).model.(*EmbedModel)
		assert.Equal(t, PreprocessCLIP, embedModel.preprocess)
		assert.True(t, embedModel.normalize)
		assert.False(t, embedModel.inputSizeConfigured)

		classifyModel := proc.Annotators[1].(*Annotator).model.(*ClassifyModel)
		assert.Equal(t, PreprocessImageNet, classifyModel.preprocess)
		assert.Equal(t, "custom_logits", classifyModel.configuredOutputName)
		assert.Equal(t, ActivationSoftmax, classifyModel.activation)
		assert.Equal(t, defaultClassifyTopK, classifyModel.topK)
		assert.False(t, classifyModel.scoreThresholdSet)
		assert.Equal(t, 0.0, classifyModel.scoreThreshold)
	})

	t.Run("invalid annotator enum flags fail fast at Startup before opening model file", func(t *testing.T) {
		cases := []struct {
			name     string
			args     []string
			wantFlag string
		}{
			{
				name: "invalid embed preprocess",
				args: []string{
					"-vision-disable-face-detector",
					"-vision-embed-model", "/nonexistent/embed.onnx",
					"-vision-embed-preprocess", "bogus",
				},
				wantFlag: "-vision-embed-preprocess",
			},
			{
				name: "invalid classify preprocess",
				args: []string{
					"-vision-disable-face-detector",
					"-vision-classify-model", "/nonexistent/classify.onnx",
					"-vision-classify-preprocess", "bogus",
				},
				wantFlag: "-vision-classify-preprocess",
			},
			{
				name: "invalid classify activation",
				args: []string{
					"-vision-disable-face-detector",
					"-vision-classify-model", "/nonexistent/classify.onnx",
					"-vision-classify-activation", "bogus",
				},
				wantFlag: "-vision-classify-activation",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				proc := testVisionProcessor(t, tc.args...)
				require.Len(t, proc.Annotators, 1)
				err := proc.Annotators[0].Startup(context.Background())
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantFlag)
				assert.Contains(t, err.Error(), "bogus")
			})
		}
	})
}
