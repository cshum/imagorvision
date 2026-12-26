package imagorvision

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestObjectTypeString(t *testing.T) {
	assert.Equal(t, "auto", ObjectAuto.String())
	assert.Equal(t, "rtdetr", ObjectRTDETR.String())
	assert.Equal(t, "yolox", ObjectYOLOX.String())
	assert.Equal(t, "yolov8", ObjectYOLOv8.String())
	assert.Equal(t, "yolov5", ObjectYOLOv5.String())
	assert.Equal(t, "yolov10", ObjectYOLOv10.String())
	assert.Equal(t, "object(99)", ObjectType(99).String())
}

func TestObjectModelAutoDetectionAndDefaults(t *testing.T) {
	t.Run("zero-value ObjectModel configures RT-DETR and YOLO safely", func(t *testing.T) {
		var mRT ObjectModel
		require.NoError(t, mRT.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"logits", "pred_boxes"},
		}))
		assert.Equal(t, ObjectRTDETR, mRT.resolvedType)
		assert.Equal(t, []string{"logits", "pred_boxes"}, mRT.OutputNames())
		assert.Equal(t, 0.5, mRT.effectiveScoreThreshold())
		assert.Len(t, mRT.labels, 80)

		var mYOLO ObjectModel
		require.NoError(t, mYOLO.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 84, 8400}},
		}))
		assert.Equal(t, ObjectYOLOv8, mYOLO.resolvedType)
		assert.Equal(t, []string{"output0"}, mYOLO.OutputNames())
		assert.Equal(t, 0.25, mYOLO.effectiveScoreThreshold())
		assert.Len(t, mYOLO.labels, 80)
	})

	t.Run("score threshold defaults depend on resolved architecture unless overridden", func(t *testing.T) {
		mAuto := NewObjectModel()
		assert.False(t, mAuto.scoreThresholdSet)
		assert.Equal(t, 0.25, mAuto.effectiveScoreThreshold())

		require.NoError(t, mAuto.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, 640, 640}, {1, 2}},
			OutputNames: []string{"labels", "boxes", "scores"},
		}))
		assert.Equal(t, ObjectRTDETR, mAuto.resolvedType)
		assert.Equal(t, 0.5, mAuto.effectiveScoreThreshold())

		mExplicitZero := NewObjectModel(WithObjectType(ObjectRTDETR), WithObjectScoreThreshold(0))
		assert.True(t, mExplicitZero.scoreThresholdSet)
		assert.Equal(t, 0.0, mExplicitZero.effectiveScoreThreshold())

		mInvalid := NewObjectModel(
			WithObjectType(ObjectRTDETR),
			WithObjectScoreThreshold(math.NaN()),
			WithObjectScoreThreshold(-0.5),
			WithObjectScoreThreshold(1.5),
		)
		assert.False(t, mInvalid.scoreThresholdSet)
		assert.Equal(t, 0.5, mInvalid.effectiveScoreThreshold())
	})

	t.Run("failed Configure restores resolvedType cleanly", func(t *testing.T) {
		m := NewObjectModel()
		err := m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 3, 20, 20}},
		})
		assert.ErrorContains(t, err, "unsupported output tensor shape")
		assert.Equal(t, ObjectAuto, m.resolvedType)

		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 84, 8400}},
		}))
		assert.Equal(t, ObjectYOLOv8, m.resolvedType)

		err = m.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 480, 640}},
			OutputNames: []string{"labels", "boxes", "scores"},
		})
		assert.ErrorContains(t, err, "non-square")
		assert.Equal(t, ObjectAuto, m.resolvedType)
	})

	t.Run("auto-detects RT-DETR postprocessed and logits schemas", func(t *testing.T) {
		mPost := NewObjectModel()
		require.NoError(t, mPost.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, 640, 640}, {1, 2}},
			OutputNames: []string{"labels", "boxes", "scores"},
		}))
		assert.Equal(t, ObjectRTDETR, mPost.resolvedType)
		assert.Equal(t, []string{"labels", "boxes", "scores"}, mPost.OutputNames())

		mLogits := NewObjectModel()
		require.NoError(t, mLogits.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"logits", "pred_boxes"},
		}))
		assert.Equal(t, ObjectRTDETR, mLogits.resolvedType)
		assert.Equal(t, []string{"logits", "pred_boxes"}, mLogits.OutputNames())
	})

	t.Run("auto-detects YOLO outputs and prepares tensor", func(t *testing.T) {
		m := NewObjectModel()
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 416, 416}},
			OutputNames:  []string{"output"},
			OutputShapes: [][]int64{{1, 3549, 85}},
		}))
		assert.Equal(t, ObjectYOLOX, m.resolvedType)
		assert.Equal(t, 416, m.inputSize)
		assert.Equal(t, []string{"output"}, m.OutputNames())

		tensors, meta, err := m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, []int64{1, 3, 416, 416}, tensors[0].Shape)
		assert.Equal(t, 416, meta.InputWidth)
	})

	t.Run("NewObjectDetector wires ObjectModel and model path", func(t *testing.T) {
		d := NewObjectDetector("/models/yolo11n.onnx", WithThreads(2))
		assert.Equal(t, "/models/yolo11n.onnx", d.runner.modelPath)
		assert.Equal(t, 2, d.runner.intraOpThreads)
		assert.IsType(t, &ObjectModel{}, d.model)
	})
}
