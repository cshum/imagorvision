package ort

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const yunetModelRelPath = "../models/face_detection_yunet_2023mar.onnx"

func yunetModelPath(t *testing.T) string {
	t.Helper()
	p, err := filepath.Abs(yunetModelRelPath)
	require.NoError(t, err)
	return p
}

func TestSessionFromFileAndBytes(t *testing.T) {
	modelPath := yunetModelPath(t)
	modelBytes, err := os.ReadFile(modelPath)
	require.NoError(t, err)

	t.Run("from file", func(t *testing.T) {
		sess, err := NewSessionFromFile(modelPath, SessionOptions{IntraOpThreads: 1})
		require.NoError(t, err)
		defer func() { require.NoError(t, sess.Close()) }()

		assert.Equal(t, []string{"input"}, sess.InputNames())
		assert.Equal(t, [][]int64{{1, 3, 640, 640}}, sess.InputShapes())
		outNames := sess.OutputNames()
		outShapes := sess.OutputShapes()
		assert.Contains(t, outNames, "cls_8")
		assert.Contains(t, outNames, "obj_8")
		assert.Contains(t, outNames, "bbox_8")
		assert.Contains(t, outNames, "cls_32")
		assert.Contains(t, outNames, "bbox_32")
		require.Len(t, outShapes, len(outNames))
		for i, sh := range outShapes {
			assert.NotEmpty(t, sh, "output %s should have a declared shape", outNames[i])
		}
		// Mutating returned shapes must not affect subsequent calls.
		origDim := outShapes[0][0]
		outShapes[0][0] = 9999
		assert.Equal(t, origDim, sess.OutputShapes()[0][0])
	})

	t.Run("from bytes", func(t *testing.T) {
		sess, err := NewSessionFromBytes(modelBytes, SessionOptions{})
		require.NoError(t, err)
		defer func() { require.NoError(t, sess.Close()) }()

		assert.Equal(t, []string{"input"}, sess.InputNames())
		assert.GreaterOrEqual(t, len(sess.OutputNames()), 9)
	})

	t.Run("empty path rejected", func(t *testing.T) {
		_, err := NewSessionFromFile("", SessionOptions{})
		assert.Error(t, err)
	})

	t.Run("empty bytes rejected", func(t *testing.T) {
		_, err := NewSessionFromBytes(nil, SessionOptions{})
		assert.Error(t, err)
	})

	t.Run("bad model bytes error", func(t *testing.T) {
		_, err := NewSessionFromBytes([]byte("not an onnx protobuf"), SessionOptions{})
		assert.Error(t, err)
	})

	t.Run("missing file error", func(t *testing.T) {
		_, err := NewSessionFromFile("/nonexistent/model.onnx", SessionOptions{})
		assert.Error(t, err)
	})
}

func TestSessionRunAndClose(t *testing.T) {
	sess, err := NewSessionFromFile(yunetModelPath(t), SessionOptions{IntraOpThreads: 1})
	require.NoError(t, err)

	input := Tensor{
		Name:    "input",
		Shape:   []int64{1, 3, 640, 640},
		Float32: make([]float32, 1*3*640*640),
	}
	wantOutputs := []string{"cls_8", "obj_8", "bbox_8"}

	outputs, err := sess.Run(context.Background(), []Tensor{input}, wantOutputs)
	require.NoError(t, err)
	require.Len(t, outputs, 3)

	// 640 / 8 = 80 => 80*80 = 6400 cells
	assert.Equal(t, "cls_8", outputs[0].Name)
	assert.Len(t, outputs[0].Float32, 6400)

	assert.Equal(t, "obj_8", outputs[1].Name)
	assert.Len(t, outputs[1].Float32, 6400)

	assert.Equal(t, "bbox_8", outputs[2].Name)
	assert.Len(t, outputs[2].Float32, 6400*4)
	t.Logf("output shapes: cls_8=%v obj_8=%v bbox_8=%v", outputs[0].Shape, outputs[1].Shape, outputs[2].Shape)

	// Idempotent Close and Run-after-Close error.
	require.NoError(t, sess.Close())
	require.NoError(t, sess.Close())

	_, err = sess.Run(context.Background(), []Tensor{input}, wantOutputs)
	assert.ErrorIs(t, err, ErrSessionClosed)
}

func TestSessionConcurrentRun(t *testing.T) {
	sess, err := NewSessionFromFile(yunetModelPath(t), SessionOptions{IntraOpThreads: 1})
	require.NoError(t, err)
	defer func() { require.NoError(t, sess.Close()) }()

	const workers = 6
	var wg sync.WaitGroup
	errs := make(chan error, workers)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			input := Tensor{
				Name:    "input",
				Shape:   []int64{1, 3, 640, 640},
				Float32: make([]float32, 1*3*640*640),
			}
			outs, err := sess.Run(context.Background(), []Tensor{input}, []string{"cls_8", "obj_8", "bbox_8"})
			if err != nil {
				errs <- err
				return
			}
			if len(outs) != 3 || len(outs[0].Float32) != 6400 {
				errs <- assert.AnError
			}
		}()
	}

	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestSessionRunValidationAndCancellation(t *testing.T) {
	sess, err := NewSessionFromFile(yunetModelPath(t), SessionOptions{IntraOpThreads: 1})
	require.NoError(t, err)
	defer func() { require.NoError(t, sess.Close()) }()

	t.Run("pre-canceled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		input := Tensor{
			Name:    "input",
			Shape:   []int64{1, 3, 64, 64},
			Float32: make([]float32, 1*3*64*64),
		}
		_, err := sess.Run(ctx, []Tensor{input}, []string{"cls_8"})
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("empty shape", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Float32: []float32{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("negative dimension", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Shape: []int64{1, -1}, Float32: []float32{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("overflow dimension", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Shape: []int64{math.MaxInt64 / 2, 4}, Float32: []float32{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("length mismatch", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Shape: []int64{1, 3, 64, 64}, Float32: make([]float32, 10)}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("both data slices set", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Shape: []int64{1}, Float32: []float32{1}, Int64: []int64{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("neither data slice set", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "input", Shape: []int64{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("empty input name", func(t *testing.T) {
		_, err := sess.Run(context.Background(), []Tensor{{Name: "", Shape: []int64{1}, Float32: []float32{1}}}, []string{"cls_8"})
		assert.Error(t, err)
	})

	t.Run("empty output names", func(t *testing.T) {
		input := Tensor{Name: "input", Shape: []int64{1, 3, 64, 64}, Float32: make([]float32, 1*3*64*64)}
		_, err := sess.Run(context.Background(), []Tensor{input}, nil)
		assert.Error(t, err)
	})

	t.Run("empty output name entry", func(t *testing.T) {
		input := Tensor{Name: "input", Shape: []int64{1, 3, 64, 64}, Float32: make([]float32, 1*3*64*64)}
		_, err := sess.Run(context.Background(), []Tensor{input}, []string{""})
		assert.Error(t, err)
	})

	t.Run("background context without run options completes cleanly", func(t *testing.T) {
		ctx := context.Background()
		require.Nil(t, ctx.Done())
		input := Tensor{
			Name:    "input",
			Shape:   []int64{1, 3, 640, 640},
			Float32: make([]float32, 1*3*640*640),
		}
		outs, err := sess.Run(ctx, []Tensor{input}, []string{"cls_8"})
		require.NoError(t, err)
		require.Len(t, outs, 1)
		assert.Len(t, outs[0].Float32, 6400)
	})

	t.Run("cancelable context completes cleanly", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		require.NotNil(t, ctx.Done())
		input := Tensor{
			Name:    "input",
			Shape:   []int64{1, 3, 640, 640},
			Float32: make([]float32, 1*3*640*640),
		}
		outs, err := sess.Run(ctx, []Tensor{input}, []string{"cls_8"})
		require.NoError(t, err)
		require.Len(t, outs, 1)
		assert.Len(t, outs[0].Float32, 6400)
	})

	t.Run("int64 tensor validation and shape element counts", func(t *testing.T) {
		et, ec, err := validateInputTensor(Tensor{
			Name:  "orig_target_sizes",
			Shape: []int64{1, 2},
			Int64: []int64{640, 480},
		})
		require.NoError(t, err)
		assert.Equal(t, 2, ec)
		assert.NotZero(t, et)

		_, _, err = validateInputTensor(Tensor{
			Name:  "orig_target_sizes",
			Shape: []int64{1, 2},
			Int64: []int64{640},
		})
		assert.Error(t, err)

		zeroCount, err := shapeElementCount([]int64{1, 0, 4})
		require.NoError(t, err)
		assert.Equal(t, 0, zeroCount)

		_, zeroEC, err := validateInputTensor(Tensor{
			Name:  "empty_int64",
			Shape: []int64{1, 0},
			Int64: []int64{},
		})
		require.NoError(t, err)
		assert.Equal(t, 0, zeroEC)
	})
}

func TestClampThreadCount(t *testing.T) {
	assert.Equal(t, 1, int(clampThreadCount(-5)))
	assert.Equal(t, 1, int(clampThreadCount(0)))
	assert.Equal(t, 4, int(clampThreadCount(4)))
	assert.Equal(t, math.MaxInt32, int(clampThreadCount(math.MaxInt)))
}
