package imagorvision

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAutoObjectModelAndConstructor(t *testing.T) {
	t.Run("unconfigured AutoObjectModel returns errors", func(t *testing.T) {
		m := NewAutoObjectModel(nil, nil)
		assert.Nil(t, m.OutputNames())
		_, _, err := m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		assert.ErrorContains(t, err, "not configured")
		_, err = m.Decode(nil, PreprocessMeta{SrcWidth: 4, SrcHeight: 4})
		assert.ErrorContains(t, err, "not configured")
	})

	t.Run("zero-value AutoObjectModel configures RT-DETR and YOLO safely", func(t *testing.T) {
		var mRT AutoObjectModel
		require.NoError(t, mRT.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"logits", "pred_boxes"},
		}))
		assert.IsType(t, &RTDETRModel{}, mRT.active)
		assert.Equal(t, []string{"logits", "pred_boxes"}, mRT.OutputNames())

		var mYOLO AutoObjectModel
		require.NoError(t, mYOLO.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 84, 8400}},
		}))
		assert.IsType(t, &YOLOModel{}, mYOLO.active)
		assert.Equal(t, []string{"output0"}, mYOLO.OutputNames())
	})

	t.Run("failed Configure leaves active nil and clears previous state", func(t *testing.T) {
		m := NewAutoObjectModel(nil, nil)
		err := m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 3, 20, 20}},
		})
		assert.ErrorContains(t, err, "unsupported output tensor shape")
		assert.Nil(t, m.active)
		assert.Nil(t, m.OutputNames())

		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 640, 640}},
			OutputNames:  []string{"output0"},
			OutputShapes: [][]int64{{1, 84, 8400}},
		}))
		require.NotNil(t, m.active)

		err = m.Configure(SessionInfo{
			InputNames:  []string{"images"},
			InputShapes: [][]int64{{1, 3, 480, 640}},
			OutputNames: []string{"labels", "boxes", "scores"},
		})
		assert.ErrorContains(t, err, "non-square")
		assert.Nil(t, m.active)
		assert.Nil(t, m.OutputNames())
		_, _, err = m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		assert.ErrorContains(t, err, "not configured")
	})

	t.Run("delegates RT-DETR postprocessed and logits schemas to RTDETRModel", func(t *testing.T) {
		mPost := NewAutoObjectModel(nil, nil)
		require.NoError(t, mPost.Configure(SessionInfo{
			InputNames:  []string{"images", "orig_target_sizes"},
			InputShapes: [][]int64{{1, 3, 640, 640}, {1, 2}},
			OutputNames: []string{"labels", "boxes", "scores"},
		}))
		assert.IsType(t, &RTDETRModel{}, mPost.active)
		assert.Equal(t, []string{"labels", "boxes", "scores"}, mPost.OutputNames())

		mLogits := NewAutoObjectModel(nil, nil)
		require.NoError(t, mLogits.Configure(SessionInfo{
			InputNames:  []string{"pixel_values"},
			InputShapes: [][]int64{{1, 3, 640, 640}},
			OutputNames: []string{"logits", "pred_boxes"},
		}))
		assert.IsType(t, &RTDETRModel{}, mLogits.active)
		assert.Equal(t, []string{"logits", "pred_boxes"}, mLogits.OutputNames())
	})

	t.Run("delegates YOLO outputs to YOLOModel", func(t *testing.T) {
		m := NewAutoObjectModel(nil, nil)
		require.NoError(t, m.Configure(SessionInfo{
			InputNames:   []string{"images"},
			InputShapes:  [][]int64{{1, 3, 416, 416}},
			OutputNames:  []string{"output"},
			OutputShapes: [][]int64{{1, 3549, 85}},
		}))
		y, ok := m.active.(*YOLOModel)
		require.True(t, ok)
		assert.Equal(t, YOLOX, y.resolvedType)
		assert.Equal(t, 416, y.inputSize)
		assert.Equal(t, []string{"output"}, m.OutputNames())

		tensors, meta, err := m.Prepare(make([]byte, 4*4*3), 4, 4, 3)
		require.NoError(t, err)
		require.Len(t, tensors, 1)
		assert.Equal(t, []int64{1, 3, 416, 416}, tensors[0].Shape)
		assert.Equal(t, 416, meta.InputWidth)
	})

	t.Run("NewYOLODetector wires YOLOModel and model path", func(t *testing.T) {
		d := NewYOLODetector("/models/yolo11n.onnx", WithThreads(2))
		assert.Equal(t, "/models/yolo11n.onnx", d.modelPath)
		assert.Equal(t, 2, d.intraOpThreads)
		assert.IsType(t, &YOLOModel{}, d.model)
	})
}
