package ort

/*
#include <stdlib.h>
#include "ort_bridge.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"unsafe"
)

// SessionOptions configures an ONNX Runtime inference session.
type SessionOptions struct {
	// IntraOpThreads controls parallelism within individual operators.
	// Values <= 0 default to 1.
	IntraOpThreads int
	// InterOpThreads controls parallelism across independent operators.
	// Values <= 0 default to 1.
	InterOpThreads int
}

// Session wraps an ONNX Runtime OrtSession for concurrent CPU inference.
type Session struct {
	mu           sync.RWMutex
	api          *C.OrtApi
	session      *C.OrtSession
	memInfo      *C.OrtMemoryInfo
	closed       bool
	inputNames   []string
	inputShapes  [][]int64
	outputNames  []string
	outputShapes [][]int64
}

func clampThreadCount(n int) C.int {
	if n <= 0 {
		return 1
	}
	if n > math.MaxInt32 {
		return math.MaxInt32
	}
	return C.int(n)
}

func buildSessionOptions(api *C.OrtApi, opts SessionOptions) (*C.OrtSessionOptions, error) {
	var cOpts *C.OrtSessionOptions
	if err := statusErr(api, C.ort_create_session_options(api, &cOpts)); err != nil {
		return nil, fmt.Errorf("ort: create session options: %w", err)
	}

	if err := statusErr(api, C.ort_set_intra_op_num_threads(api, cOpts, clampThreadCount(opts.IntraOpThreads))); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set intra-op threads: %w", err)
	}
	if err := statusErr(api, C.ort_set_inter_op_num_threads(api, cOpts, clampThreadCount(opts.InterOpThreads))); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set inter-op threads: %w", err)
	}
	if err := statusErr(api, C.ort_set_session_graph_optimization_level(api, cOpts, C.ORT_ENABLE_ALL)); err != nil {
		C.ort_release_session_options(api, cOpts)
		return nil, fmt.Errorf("ort: set graph optimization level: %w", err)
	}
	return cOpts, nil
}

func newSession(
	opts SessionOptions,
	create func(api *C.OrtApi, env *C.OrtEnv, cOpts *C.OrtSessionOptions) (*C.OrtSession, error),
) (*Session, error) {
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

	cSess, err := create(api, env, cOpts)
	if err != nil {
		releaseEnv()
		return nil, err
	}

	var memInfo *C.OrtMemoryInfo
	if err := statusErr(api, C.ort_create_cpu_memory_info(api, &memInfo)); err != nil {
		C.ort_release_session(api, cSess)
		releaseEnv()
		return nil, fmt.Errorf("ort: create cpu memory info: %w", err)
	}

	meta, err := queryIOMetadata(api, cSess)
	if err != nil {
		C.ort_release_memory_info(api, memInfo)
		C.ort_release_session(api, cSess)
		releaseEnv()
		return nil, err
	}

	return &Session{
		api:          api,
		session:      cSess,
		memInfo:      memInfo,
		inputNames:   meta.inputNames,
		inputShapes:  meta.inputShapes,
		outputNames:  meta.outputNames,
		outputShapes: meta.outputShapes,
	}, nil
}

// NewSessionFromFile loads an ONNX model from a file path.
func NewSessionFromFile(path string, opts SessionOptions) (*Session, error) {
	if path == "" {
		return nil, errors.New("ort: model path is empty")
	}
	return newSession(opts, func(api *C.OrtApi, env *C.OrtEnv, cOpts *C.OrtSessionOptions) (*C.OrtSession, error) {
		cPath := C.CString(path)
		defer C.free(unsafe.Pointer(cPath))

		var cSess *C.OrtSession
		if err := statusErr(api, C.ort_create_session(api, env, cPath, cOpts, &cSess)); err != nil {
			return nil, fmt.Errorf("ort: create session from file %q: %w", path, err)
		}
		return cSess, nil
	})
}

// NewSessionFromBytes loads an ONNX model from an in-memory buffer.
func NewSessionFromBytes(data []byte, opts SessionOptions) (*Session, error) {
	if len(data) == 0 {
		return nil, errors.New("ort: model bytes are empty")
	}
	return newSession(opts, func(api *C.OrtApi, env *C.OrtEnv, cOpts *C.OrtSessionOptions) (*C.OrtSession, error) {
		var cSess *C.OrtSession
		err := statusErr(api, C.ort_create_session_from_array(
			api,
			env,
			unsafe.Pointer(&data[0]),
			C.size_t(len(data)),
			cOpts,
			&cSess,
		))
		runtime.KeepAlive(data)
		if err != nil {
			return nil, fmt.Errorf("ort: create session from bytes: %w", err)
		}
		return cSess, nil
	})
}

type ioMetadata struct {
	inputNames   []string
	inputShapes  [][]int64
	outputNames  []string
	outputShapes [][]int64
}

func readOrtName(api *C.OrtApi, alloc *C.OrtAllocator, cname *C.char, kind string, index int) (string, error) {
	name := C.GoString(cname)
	if err := statusErr(api, C.ort_allocator_free(api, alloc, unsafe.Pointer(cname))); err != nil {
		return "", fmt.Errorf("ort: free %s name %d: %w", kind, index, err)
	}
	return name, nil
}

func queryIOMetadata(api *C.OrtApi, sess *C.OrtSession) (ioMetadata, error) {
	var alloc *C.OrtAllocator
	if err := statusErr(api, C.ort_get_allocator_with_default_options(api, &alloc)); err != nil {
		return ioMetadata{}, fmt.Errorf("ort: get default allocator: %w", err)
	}

	var inCount C.size_t
	if err := statusErr(api, C.ort_session_get_input_count(api, sess, &inCount)); err != nil {
		return ioMetadata{}, fmt.Errorf("ort: get input count: %w", err)
	}
	meta := ioMetadata{
		inputNames:  make([]string, int(inCount)),
		inputShapes: make([][]int64, int(inCount)),
	}
	for i := range int(inCount) {
		var cname *C.char
		if err := statusErr(api, C.ort_session_get_input_name(api, sess, C.size_t(i), alloc, &cname)); err != nil {
			return ioMetadata{}, fmt.Errorf("ort: get input name %d: %w", i, err)
		}
		name, err := readOrtName(api, alloc, cname, "input", i)
		if err != nil {
			return ioMetadata{}, err
		}
		meta.inputNames[i] = name

		shape, err := queryInputShape(api, sess, i)
		if err != nil {
			return ioMetadata{}, err
		}
		meta.inputShapes[i] = shape
	}

	var outCount C.size_t
	if err := statusErr(api, C.ort_session_get_output_count(api, sess, &outCount)); err != nil {
		return ioMetadata{}, fmt.Errorf("ort: get output count: %w", err)
	}
	meta.outputNames = make([]string, int(outCount))
	meta.outputShapes = make([][]int64, int(outCount))
	for i := range int(outCount) {
		var cname *C.char
		if err := statusErr(api, C.ort_session_get_output_name(api, sess, C.size_t(i), alloc, &cname)); err != nil {
			return ioMetadata{}, fmt.Errorf("ort: get output name %d: %w", i, err)
		}
		name, err := readOrtName(api, alloc, cname, "output", i)
		if err != nil {
			return ioMetadata{}, err
		}
		meta.outputNames[i] = name

		shape, err := queryOutputShape(api, sess, i)
		if err != nil {
			return ioMetadata{}, err
		}
		meta.outputShapes[i] = shape
	}
	return meta, nil
}

func queryTensorShape(api *C.OrtApi, typeInfo *C.OrtTypeInfo) ([]int64, error) {
	var tensorInfo *C.OrtTensorTypeAndShapeInfo
	if err := statusErr(api, C.ort_cast_type_info_to_tensor_info(api, typeInfo, &tensorInfo)); err != nil {
		return nil, fmt.Errorf("cast type info: %w", err)
	}
	if tensorInfo == nil {
		return nil, nil
	}
	return readDimensions(api, tensorInfo)
}

func queryInputShape(api *C.OrtApi, sess *C.OrtSession, index int) ([]int64, error) {
	var typeInfo *C.OrtTypeInfo
	if err := statusErr(api, C.ort_session_get_input_type_info(api, sess, C.size_t(index), &typeInfo)); err != nil {
		return nil, fmt.Errorf("ort: get input type info %d: %w", index, err)
	}
	defer C.ort_release_type_info(api, typeInfo)

	shape, err := queryTensorShape(api, typeInfo)
	if err != nil {
		return nil, fmt.Errorf("ort: input %d: %w", index, err)
	}
	return shape, nil
}

func queryOutputShape(api *C.OrtApi, sess *C.OrtSession, index int) ([]int64, error) {
	var typeInfo *C.OrtTypeInfo
	if err := statusErr(api, C.ort_session_get_output_type_info(api, sess, C.size_t(index), &typeInfo)); err != nil {
		return nil, fmt.Errorf("ort: get output type info %d: %w", index, err)
	}
	defer C.ort_release_type_info(api, typeInfo)

	shape, err := queryTensorShape(api, typeInfo)
	if err != nil {
		return nil, fmt.Errorf("ort: output %d: %w", index, err)
	}
	return shape, nil
}

func cloneShapes(shapes [][]int64) [][]int64 {
	out := make([][]int64, len(shapes))
	for i, sh := range shapes {
		out[i] = slices.Clone(sh)
	}
	return out
}

// InputNames returns a copy of the model's input tensor names.
func (s *Session) InputNames() []string {
	return slices.Clone(s.inputNames)
}

// InputShapes returns a copy of the model's declared input tensor shapes.
// Dynamic dimensions are represented as -1.
func (s *Session) InputShapes() [][]int64 {
	return cloneShapes(s.inputShapes)
}

// OutputNames returns a copy of the model's output tensor names.
func (s *Session) OutputNames() []string {
	return slices.Clone(s.outputNames)
}

// OutputShapes returns a copy of the model's declared output tensor shapes.
// Dynamic dimensions are represented as -1.
func (s *Session) OutputShapes() [][]int64 {
	return cloneShapes(s.outputShapes)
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
	if s.memInfo != nil {
		C.ort_release_memory_info(s.api, s.memInfo)
		s.memInfo = nil
	}
	if s.session != nil {
		C.ort_release_session(s.api, s.session)
		s.session = nil
	}
	releaseEnv()
	return nil
}
