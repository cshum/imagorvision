package ort

/*
#cgo pkg-config: libonnxruntime
#include <stdlib.h>
#include <string.h>
#include "ort_bridge.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// ErrSessionClosed is returned when Run is called on a closed Session.
var ErrSessionClosed = errors.New("ort: session is closed")

// SessionOptions configures an ONNX Runtime inference session.
type SessionOptions struct {
	// IntraOpThreads controls parallelism within individual operators.
	// Values <= 0 default to 1.
	IntraOpThreads int
	// InterOpThreads controls parallelism across independent operators.
	// Values <= 0 default to 1.
	InterOpThreads int
}

// Tensor represents a named ONNX input or output tensor.
// Exactly one of Float32 or Int64 must be non-nil.
type Tensor struct {
	Name    string
	Shape   []int64
	Float32 []float32
	Int64   []int64
}

// Session wraps an ONNX Runtime OrtSession for concurrent CPU inference.
type Session struct {
	mu          sync.RWMutex
	api         *C.OrtApi
	session     *C.OrtSession
	closed      bool
	inputNames  []string
	inputShapes [][]int64
	outputNames []string
}

var (
	envMu       sync.Mutex
	globalAPI   *C.OrtApi
	globalEnv   *C.OrtEnv
	envRefCount int
)

func getAPI() (*C.OrtApi, error) {
	if globalAPI != nil {
		return globalAPI, nil
	}
	api := C.ort_get_api()
	if api == nil {
		return nil, errors.New("ort: failed to resolve ONNX Runtime C API")
	}
	globalAPI = api
	return api, nil
}

func acquireEnv() (*C.OrtApi, *C.OrtEnv, error) {
	envMu.Lock()
	defer envMu.Unlock()

	api, err := getAPI()
	if err != nil {
		return nil, nil, err
	}
	if globalEnv == nil {
		logID := C.CString("imagoronnx")
		defer C.free(unsafe.Pointer(logID))

		var env *C.OrtEnv
		if err := statusErr(api, C.ort_create_env(api, C.ORT_LOGGING_LEVEL_WARNING, logID, &env)); err != nil {
			return nil, nil, fmt.Errorf("ort: create env: %w", err)
		}
		globalEnv = env
	}
	envRefCount++
	return api, globalEnv, nil
}

func releaseEnv() {
	envMu.Lock()
	defer envMu.Unlock()

	if envRefCount <= 0 {
		return
	}
	envRefCount--
	if envRefCount == 0 && globalEnv != nil {
		C.ort_release_env(globalAPI, globalEnv)
		globalEnv = nil
	}
}

func statusErr(api *C.OrtApi, status *C.OrtStatus) error {
	if status == nil {
		return nil
	}
	msg := C.GoString(C.ort_status_message(api, status))
	C.ort_release_status(api, status)
	return errors.New(msg)
}

func buildSessionOptions(api *C.OrtApi, opts SessionOptions) (*C.OrtSessionOptions, error) {
	var cOpts *C.OrtSessionOptions
	if err := statusErr(api, C.ort_create_session_options(api, &cOpts)); err != nil {
		return nil, fmt.Errorf("ort: create session options: %w", err)
	}

	intra := opts.IntraOpThreads
	if intra <= 0 {
		intra = 1
	}
	inter := opts.InterOpThreads
	if inter <= 0 {
		inter = 1
	}

	if err := statusErr(api, C.ort_set_intra_op_num_threads(api, cOpts, C.int(intra))); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set intra-op threads: %w", err)
	}
	if err := statusErr(api, C.ort_set_inter_op_num_threads(api, cOpts, C.int(inter))); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set inter-op threads: %w", err)
	}
	if err := statusErr(api, C.ort_set_session_graph_optimization_level(api, cOpts, C.ORT_ENABLE_ALL)); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set graph optimization level: %w", err)
	}
	return cOpts, nil
}

func queryIOMetadata(api *C.OrtApi, sess *C.OrtSession) (inputs []string, inputShapes [][]int64, outputs []string, err error) {
	var alloc *C.OrtAllocator
	if err := statusErr(api, C.ort_get_allocator_with_default_options(api, &alloc)); err != nil {
		return nil, nil, nil, fmt.Errorf("ort: get default allocator: %w", err)
	}

	var inCount C.size_t
	if err := statusErr(api, C.ort_session_get_input_count(api, sess, &inCount)); err != nil {
		return nil, nil, nil, fmt.Errorf("ort: get input count: %w", err)
	}
	inputs = make([]string, int(inCount))
	inputShapes = make([][]int64, int(inCount))
	for i := range int(inCount) {
		var cname *C.char
		if err := statusErr(api, C.ort_session_get_input_name(api, sess, C.size_t(i), alloc, &cname)); err != nil {
			return nil, nil, nil, fmt.Errorf("ort: get input name %d: %w", i, err)
		}
		inputs[i] = C.GoString(cname)
		if err := statusErr(api, C.ort_allocator_free(api, alloc, unsafe.Pointer(cname))); err != nil {
			return nil, nil, nil, fmt.Errorf("ort: free input name %d: %w", i, err)
		}

		shape, err := queryInputShape(api, sess, i)
		if err != nil {
			return nil, nil, nil, err
		}
		inputShapes[i] = shape
	}

	var outCount C.size_t
	if err := statusErr(api, C.ort_session_get_output_count(api, sess, &outCount)); err != nil {
		return nil, nil, nil, fmt.Errorf("ort: get output count: %w", err)
	}
	outputs = make([]string, int(outCount))
	for i := range int(outCount) {
		var cname *C.char
		if err := statusErr(api, C.ort_session_get_output_name(api, sess, C.size_t(i), alloc, &cname)); err != nil {
			return nil, nil, nil, fmt.Errorf("ort: get output name %d: %w", i, err)
		}
		outputs[i] = C.GoString(cname)
		if err := statusErr(api, C.ort_allocator_free(api, alloc, unsafe.Pointer(cname))); err != nil {
			return nil, nil, nil, fmt.Errorf("ort: free output name %d: %w", i, err)
		}
	}
	return inputs, inputShapes, outputs, nil
}

func queryInputShape(api *C.OrtApi, sess *C.OrtSession, index int) ([]int64, error) {
	var typeInfo *C.OrtTypeInfo
	if err := statusErr(api, C.ort_session_get_input_type_info(api, sess, C.size_t(index), &typeInfo)); err != nil {
		return nil, fmt.Errorf("ort: get input type info %d: %w", index, err)
	}
	defer C.ort_release_type_info(api, typeInfo)

	var tensorInfo *C.OrtTensorTypeAndShapeInfo
	if err := statusErr(api, C.ort_cast_type_info_to_tensor_info(api, typeInfo, &tensorInfo)); err != nil {
		return nil, fmt.Errorf("ort: cast input type info %d: %w", index, err)
	}
	if tensorInfo == nil {
		return nil, nil
	}

	var dimCount C.size_t
	if err := statusErr(api, C.ort_get_dimensions_count(api, tensorInfo, &dimCount)); err != nil {
		return nil, fmt.Errorf("ort: get input dims count %d: %w", index, err)
	}
	if dimCount == 0 {
		return nil, nil
	}
	cDims := C.malloc(dimCount * C.size_t(unsafe.Sizeof(C.int64_t(0))))
	if cDims == nil {
		return nil, errors.New("ort: out of memory allocating input dimensions")
	}
	defer C.free(cDims)
	if err := statusErr(api, C.ort_get_dimensions(api, tensorInfo, (*C.int64_t)(cDims), dimCount)); err != nil {
		return nil, fmt.Errorf("ort: get input dims %d: %w", index, err)
	}
	shape := make([]int64, int(dimCount))
	for i, d := range unsafe.Slice((*C.int64_t)(cDims), int(dimCount)) {
		shape[i] = int64(d)
	}
	return shape, nil
}

// NewSessionFromFile loads an ONNX model from a file path.
func NewSessionFromFile(path string, opts SessionOptions) (*Session, error) {
	if path == "" {
		return nil, errors.New("ort: model path is empty")
	}
	api, env, err := acquireEnv()
	if err != nil {
		return nil, err
	}

	cOpts, err := buildSessionOptions(api, opts)
	if err != nil {
		releaseEnv()
		return nil, err
	}
	defer C.ort_release_session_options(api, cOpts)

	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var cSess *C.OrtSession
	if err := statusErr(api, C.ort_create_session(api, env, cPath, cOpts, &cSess)); err != nil {
		releaseEnv()
		return nil, fmt.Errorf("ort: create session from file %q: %w", path, err)
	}

	inNames, inShapes, outNames, err := queryIOMetadata(api, cSess)
	if err != nil {
		C.ort_release_session(api, cSess)
		releaseEnv()
		return nil, err
	}

	return &Session{
		api:         api,
		session:     cSess,
		inputNames:  inNames,
		inputShapes: inShapes,
		outputNames: outNames,
	}, nil
}

// NewSessionFromBytes loads an ONNX model from an in-memory buffer.
func NewSessionFromBytes(data []byte, opts SessionOptions) (*Session, error) {
	if len(data) == 0 {
		return nil, errors.New("ort: model bytes are empty")
	}
	api, env, err := acquireEnv()
	if err != nil {
		return nil, err
	}

	cOpts, err := buildSessionOptions(api, opts)
	if err != nil {
		releaseEnv()
		return nil, err
	}
	defer C.ort_release_session_options(api, cOpts)

	var cSess *C.OrtSession
	err = statusErr(api, C.ort_create_session_from_array(
		api,
		env,
		unsafe.Pointer(&data[0]),
		C.size_t(len(data)),
		cOpts,
		&cSess,
	))
	runtime.KeepAlive(data)
	if err != nil {
		releaseEnv()
		return nil, fmt.Errorf("ort: create session from bytes: %w", err)
	}

	inNames, inShapes, outNames, err := queryIOMetadata(api, cSess)
	if err != nil {
		C.ort_release_session(api, cSess)
		releaseEnv()
		return nil, err
	}

	return &Session{
		api:         api,
		session:     cSess,
		inputNames:  inNames,
		inputShapes: inShapes,
		outputNames: outNames,
	}, nil
}

// InputNames returns a copy of the model's input tensor names.
func (s *Session) InputNames() []string {
	out := make([]string, len(s.inputNames))
	copy(out, s.inputNames)
	return out
}

// InputShapes returns a copy of the model's declared input tensor shapes.
// Dynamic dimensions are represented as -1.
func (s *Session) InputShapes() [][]int64 {
	out := make([][]int64, len(s.inputShapes))
	for i, sh := range s.inputShapes {
		if sh != nil {
			cp := make([]int64, len(sh))
			copy(cp, sh)
			out[i] = cp
		}
	}
	return out
}

// OutputNames returns a copy of the model's output tensor names.
func (s *Session) OutputNames() []string {
	out := make([]string, len(s.outputNames))
	copy(out, s.outputNames)
	return out
}

// Close releases the underlying ONNX Runtime session. It waits for in-flight
// Run calls to complete and is safe to call multiple times.
func (s *Session) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil
	}
	s.closed = true
	if s.session != nil {
		C.ort_release_session(s.api, s.session)
		s.session = nil
	}
	releaseEnv()
	return nil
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

// Run executes inference with the given input tensors and returns the requested
// output tensors copied into Go memory.
func (s *Session) Run(ctx context.Context, inputs []Tensor, outputNames []string) ([]Tensor, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(inputs) == 0 {
		return nil, errors.New("ort: at least one input tensor is required")
	}
	if len(outputNames) == 0 {
		return nil, errors.New("ort: at least one output name is required")
	}

	elemTypes := make([]C.ONNXTensorElementDataType, len(inputs))
	elemCounts := make([]int, len(inputs))
	for i, in := range inputs {
		et, ec, err := validateInputTensor(in)
		if err != nil {
			return nil, err
		}
		elemTypes[i] = et
		elemCounts[i] = ec
	}
	for i, name := range outputNames {
		if name == "" {
			return nil, fmt.Errorf("ort: output name at index %d is empty", i)
		}
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.closed || s.session == nil {
		return nil, ErrSessionClosed
	}

	api := s.api

	var memInfo *C.OrtMemoryInfo
	if err := statusErr(api, C.ort_create_cpu_memory_info(api, &memInfo)); err != nil {
		return nil, fmt.Errorf("ort: create cpu memory info: %w", err)
	}
	defer C.ort_release_memory_info(api, memInfo)

	var runOpts *C.OrtRunOptions
	if err := statusErr(api, C.ort_create_run_options(api, &runOpts)); err != nil {
		return nil, fmt.Errorf("ort: create run options: %w", err)
	}
	defer C.ort_release_run_options(api, runOpts)

	// Allocate C arrays for names, input tensors, and output handles.
	inNamePtrs := make([]*C.char, len(inputs))
	inValPtrs := make([]*C.OrtValue, len(inputs))
	cBuffers := make([]unsafe.Pointer, 0, len(inputs)*2+4)
	freeAll := func() {
		for _, v := range inValPtrs {
			if v != nil {
				C.ort_release_value(api, v)
			}
		}
		for _, p := range inNamePtrs {
			if p != nil {
				C.free(unsafe.Pointer(p))
			}
		}
		for _, p := range cBuffers {
			if p != nil {
				C.free(p)
			}
		}
	}
	defer freeAll()

	for i, in := range inputs {
		inNamePtrs[i] = C.CString(in.Name)

		shapeBytes := C.size_t(len(in.Shape)) * C.size_t(unsafe.Sizeof(C.int64_t(0)))
		cShape := C.malloc(shapeBytes)
		if cShape == nil {
			return nil, errors.New("ort: out of memory allocating tensor shape")
		}
		cBuffers = append(cBuffers, cShape)
		shapeSlice := unsafe.Slice((*C.int64_t)(cShape), len(in.Shape))
		for j, d := range in.Shape {
			shapeSlice[j] = C.int64_t(d)
		}

		var dataBytes C.size_t
		if elemTypes[i] == C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
			dataBytes = C.size_t(elemCounts[i]) * C.size_t(unsafe.Sizeof(C.float(0)))
		} else {
			dataBytes = C.size_t(elemCounts[i]) * C.size_t(unsafe.Sizeof(C.int64_t(0)))
		}

		allocBytes := dataBytes
		if allocBytes == 0 {
			allocBytes = 1
		}
		cData := C.malloc(allocBytes)
		if cData == nil {
			return nil, errors.New("ort: out of memory allocating tensor data")
		}
		cBuffers = append(cBuffers, cData)
		if dataBytes > 0 {
			if elemTypes[i] == C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
				C.memcpy(cData, unsafe.Pointer(&in.Float32[0]), dataBytes)
				runtime.KeepAlive(in.Float32)
			} else {
				C.memcpy(cData, unsafe.Pointer(&in.Int64[0]), dataBytes)
				runtime.KeepAlive(in.Int64)
			}
		}

		var ortVal *C.OrtValue
		err := statusErr(api, C.ort_create_tensor_with_data(
			api,
			memInfo,
			cData,
			dataBytes,
			(*C.int64_t)(cShape),
			C.size_t(len(in.Shape)),
			elemTypes[i],
			&ortVal,
		))
		if err != nil {
			return nil, fmt.Errorf("ort: create input tensor %q: %w", in.Name, err)
		}
		inValPtrs[i] = ortVal
	}

	outNamePtrs := make([]*C.char, len(outputNames))
	defer func() {
		for _, p := range outNamePtrs {
			if p != nil {
				C.free(unsafe.Pointer(p))
			}
		}
	}()
	for i, name := range outputNames {
		outNamePtrs[i] = C.CString(name)
	}

	cInNames := C.malloc(C.size_t(len(inputs)) * C.size_t(unsafe.Sizeof((*C.char)(nil))))
	cInVals := C.malloc(C.size_t(len(inputs)) * C.size_t(unsafe.Sizeof((*C.OrtValue)(nil))))
	cOutNames := C.malloc(C.size_t(len(outputNames)) * C.size_t(unsafe.Sizeof((*C.char)(nil))))
	cOutVals := C.calloc(C.size_t(len(outputNames)), C.size_t(unsafe.Sizeof((*C.OrtValue)(nil))))
	if cInNames == nil || cInVals == nil || cOutNames == nil || cOutVals == nil {
		C.free(cInNames)
		C.free(cInVals)
		C.free(cOutNames)
		C.free(cOutVals)
		return nil, errors.New("ort: out of memory allocating run arrays")
	}
	cBuffers = append(cBuffers, cInNames, cInVals, cOutNames, cOutVals)

	copy(unsafe.Slice((**C.char)(cInNames), len(inputs)), inNamePtrs)
	copy(unsafe.Slice((**C.OrtValue)(cInVals), len(inputs)), inValPtrs)
	copy(unsafe.Slice((**C.char)(cOutNames), len(outputNames)), outNamePtrs)

	outValSlice := unsafe.Slice((**C.OrtValue)(cOutVals), len(outputNames))
	defer func() {
		for _, v := range outValSlice {
			if v != nil {
				C.ort_release_value(api, v)
			}
		}
	}()

	// Wire context cancellation to OrtRunOptions::SetTerminate.
	var termMu sync.Mutex
	finished := false
	if doneCh := ctx.Done(); doneCh != nil {
		stopWatch := make(chan struct{})
		defer close(stopWatch)
		go func() {
			select {
			case <-doneCh:
				termMu.Lock()
				if !finished {
					_ = statusErr(api, C.ort_run_options_set_terminate(api, runOpts))
				}
				termMu.Unlock()
			case <-stopWatch:
			}
		}()
	}

	runErr := statusErr(api, C.ort_run(
		api,
		s.session,
		runOpts,
		(**C.char)(cInNames),
		(**C.OrtValue)(cInVals),
		C.size_t(len(inputs)),
		(**C.char)(cOutNames),
		C.size_t(len(outputNames)),
		(**C.OrtValue)(cOutVals),
	))

	termMu.Lock()
	finished = true
	termMu.Unlock()

	if runErr != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, fmt.Errorf("ort: run terminated (%w): %v", ctxErr, runErr)
		}
		return nil, fmt.Errorf("ort: run: %w", runErr)
	}

	results := make([]Tensor, len(outputNames))
	for i, name := range outputNames {
		t, err := extractOutputTensor(api, name, outValSlice[i])
		if err != nil {
			return nil, err
		}
		results[i] = t
	}
	return results, nil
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

	var dimCount C.size_t
	if err := statusErr(api, C.ort_get_dimensions_count(api, info, &dimCount)); err != nil {
		return Tensor{}, fmt.Errorf("ort: output tensor %q dims count: %w", name, err)
	}

	shape := make([]int64, int(dimCount))
	if dimCount > 0 {
		cDims := C.malloc(dimCount * C.size_t(unsafe.Sizeof(C.int64_t(0))))
		if cDims == nil {
			return Tensor{}, errors.New("ort: out of memory allocating output dimensions")
		}
		defer C.free(cDims)
		if err := statusErr(api, C.ort_get_dimensions(api, info, (*C.int64_t)(cDims), dimCount)); err != nil {
			return Tensor{}, fmt.Errorf("ort: output tensor %q dims: %w", name, err)
		}
		for i, d := range unsafe.Slice((*C.int64_t)(cDims), int(dimCount)) {
			shape[i] = int64(d)
		}
	}

	var elemCount int
	if len(shape) == 0 {
		elemCount = 1
	} else {
		var err error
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
		dst := make([]float32, elemCount)
		if elemCount > 0 {
			var raw unsafe.Pointer
			if err := statusErr(api, C.ort_get_tensor_mutable_data(api, val, &raw)); err != nil {
				return Tensor{}, fmt.Errorf("ort: output tensor %q data: %w", name, err)
			}
			copy(dst, unsafe.Slice((*float32)(raw), elemCount))
		}
		out.Float32 = dst
	case C.ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
		dst := make([]int64, elemCount)
		if elemCount > 0 {
			var raw unsafe.Pointer
			if err := statusErr(api, C.ort_get_tensor_mutable_data(api, val, &raw)); err != nil {
				return Tensor{}, fmt.Errorf("ort: output tensor %q data: %w", name, err)
			}
			copy(dst, unsafe.Slice((*int64)(raw), elemCount))
		}
		out.Int64 = dst
	default:
		return Tensor{}, fmt.Errorf("ort: output tensor %q has unsupported element type %d", name, int(elemType))
	}

	return out, nil
}
