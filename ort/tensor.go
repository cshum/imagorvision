package ort

/*
#include "ort_bridge.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"unsafe"
)

// Tensor represents a named ONNX input or output tensor.
// Exactly one of Float32 or Int64 must be non-nil.
type Tensor struct {
	Name    string
	Shape   []int64
	Float32 []float32
	Int64   []int64
}

func shapeElementCount(shape []int64) (int, error) {
	if len(shape) == 0 {
		return 0, errors.New("ort: tensor shape is empty")
	}
	total := int64(1)
	for i, dim := range shape {
		if dim < 0 {
			return 0, fmt.Errorf("ort: tensor shape dimension %d is negative (%d)", i, dim)
		}
		if dim == 0 {
			total = 0
			continue
		}
		if total > 0 && dim > math.MaxInt64/total {
			return 0, errors.New("ort: tensor shape overflows int64")
		}
		total *= dim
	}
	if total > int64(math.MaxInt) {
		return 0, errors.New("ort: tensor element count overflows int")
	}
	return int(total), nil
}

func validateInputTensor(t Tensor) (elemType C.ONNXTensorElementDataType, elemCount int, err error) {
	if t.Name == "" {
		return 0, 0, errors.New("ort: input tensor name is empty")
	}
	hasFloat := t.Float32 != nil
	hasInt := t.Int64 != nil
	if hasFloat == hasInt {
		return 0, 0, fmt.Errorf("ort: input tensor %q must set exactly one of Float32 or Int64", t.Name)
	}
	elemCount, err = shapeElementCount(t.Shape)
	if err != nil {
		return 0, 0, fmt.Errorf("ort: input tensor %q: %w", t.Name, err)
	}
	if hasFloat {
		if len(t.Float32) != elemCount {
			return 0, 0, fmt.Errorf("ort: input tensor %q shape expects %d elements, got %d float32 values", t.Name, elemCount, len(t.Float32))
		}
		return C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, elemCount, nil
	}
	if len(t.Int64) != elemCount {
		return 0, 0, fmt.Errorf("ort: input tensor %q shape expects %d elements, got %d int64 values", t.Name, elemCount, len(t.Int64))
	}
	return C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, elemCount, nil
}

func readDimensions(api *C.OrtApi, info *C.OrtTensorTypeAndShapeInfo) ([]int64, error) {
	var dimCount C.size_t
	if err := statusErr(api, C.ort_get_dimensions_count(api, info, &dimCount)); err != nil {
		return nil, fmt.Errorf("get dims count: %w", err)
	}
	if dimCount == 0 {
		return nil, nil
	}
	shape := make([]int64, int(dimCount))
	if err := statusErr(api, C.ort_get_dimensions(api, info, (*C.int64_t)(unsafe.Pointer(&shape[0])), dimCount)); err != nil {
		return nil, fmt.Errorf("get dims: %w", err)
	}
	runtime.KeepAlive(shape)
	return shape, nil
}

func copyTensorData[T float32 | int64](api *C.OrtApi, val *C.OrtValue, name string, elemCount int) ([]T, error) {
	dst := make([]T, elemCount)
	if elemCount == 0 {
		return dst, nil
	}
	var raw unsafe.Pointer
	if err := statusErr(api, C.ort_get_tensor_mutable_data(api, val, &raw)); err != nil {
		return nil, fmt.Errorf("ort: output tensor %q data: %w", name, err)
	}
	if raw == nil {
		return nil, fmt.Errorf("ort: output tensor %q has nil data pointer", name)
	}
	copy(dst, unsafe.Slice((*T)(raw), elemCount))
	return dst, nil
}

func extractOutputTensor(api *C.OrtApi, name string, val *C.OrtValue) (Tensor, error) {
	if val == nil {
		return Tensor{}, fmt.Errorf("ort: output tensor %q is nil", name)
	}

	var info *C.OrtTensorTypeAndShapeInfo
	if err := statusErr(api, C.ort_get_tensor_type_and_shape(api, val, &info)); err != nil {
		return Tensor{}, fmt.Errorf("ort: output tensor %q type/shape: %w", name, err)
	}
	defer C.ort_release_tensor_type_and_shape_info(api, info)

	var elemType C.ONNXTensorElementDataType
	if err := statusErr(api, C.ort_get_tensor_element_type(api, info, &elemType)); err != nil {
		return Tensor{}, fmt.Errorf("ort: output tensor %q element type: %w", name, err)
	}

	shape, err := readDimensions(api, info)
	if err != nil {
		return Tensor{}, fmt.Errorf("ort: output tensor %q %w", name, err)
	}

	elemCount := 1
	if len(shape) > 0 {
		elemCount, err = shapeElementCount(shape)
		if err != nil {
			return Tensor{}, fmt.Errorf("ort: output tensor %q: %w", name, err)
		}
	}

	out := Tensor{
		Name:  name,
		Shape: shape,
	}

	switch elemType {
	case C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
		data, err := copyTensorData[float32](api, val, name, elemCount)
		if err != nil {
			return Tensor{}, err
		}
		out.Float32 = data
	case C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
		data, err := copyTensorData[int64](api, val, name, elemCount)
		if err != nil {
			return Tensor{}, err
		}
		out.Int64 = data
	default:
		return Tensor{}, fmt.Errorf("ort: output tensor %q has unsupported element type %d", name, int(elemType))
	}

	return out, nil
}
