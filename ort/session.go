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
	if err := statusErr(api, C.ort_set_inter_op_num_threads(api, cOpts, 1)); err != nil {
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

	cSess, err := create(api, env, cOpts)
	C.ort_release_session_options(api, cOpts)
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

func queryIOMetadata(api *C.OrtApi, sess *C.OrtSession) (ioMetadata, error) {
	var alloc *C.OrtAllocator
	if err := statusErr(api, C.ort_get_allocator_with_default_options(api, &alloc)); err != nil {
		return ioMetadata{}, fmt.Errorf("ort: get default allocator: %w", err)
	}

	inNames, inShapes, err := queryPorts(
		api, alloc, "input",
		func(out *C.size_t) *C.OrtStatus { return C.ort_session_get_input_count(api, sess, out) },
		func(i C.size_t, out **C.char) *C.OrtStatus {
			return C.ort_session_get_input_name(api, sess, i, alloc, out)
		},
		func(i C.size_t, out **C.OrtTypeInfo) *C.OrtStatus {
			return C.ort_session_get_input_type_info(api, sess, i, out)
		},
	)
	if err != nil {
		return ioMetadata{}, err
	}

	outNames, outShapes, err := queryPorts(
		api, alloc, "output",
		func(out *C.size_t) *C.OrtStatus { return C.ort_session_get_output_count(api, sess, out) },
		func(i C.size_t, out **C.char) *C.OrtStatus {
			return C.ort_session_get_output_name(api, sess, i, alloc, out)
		},
		func(i C.size_t, out **C.OrtTypeInfo) *C.OrtStatus {
			return C.ort_session_get_output_type_info(api, sess, i, out)
		},
	)
	if err != nil {
		return ioMetadata{}, err
	}

	return ioMetadata{
		inputNames:   inNames,
		inputShapes:  inShapes,
		outputNames:  outNames,
		outputShapes: outShapes,
	}, nil
}

func queryPorts(
	api *C.OrtApi,
	alloc *C.OrtAllocator,
	kind string,
	getCount func(*C.size_t) *C.OrtStatus,
	getName func(C.size_t, **C.char) *C.OrtStatus,
	getTypeInfo func(C.size_t, **C.OrtTypeInfo) *C.OrtStatus,
) ([]string, [][]int64, error) {
	var count C.size_t
	if err := statusErr(api, getCount(&count)); err != nil {
		return nil, nil, fmt.Errorf("ort: get %s count: %w", kind, err)
	}
	n := int(count)
	names := make([]string, n)
	shapes := make([][]int64, n)
	for i := range n {
		var cname *C.char
		if err := statusErr(api, getName(C.size_t(i), &cname)); err != nil {
			return nil, nil, fmt.Errorf("ort: get %s name %d: %w", kind, i, err)
		}
		name := C.GoString(cname)
		if err := statusErr(api, C.ort_allocator_free(api, alloc, unsafe.Pointer(cname))); err != nil {
			return nil, nil, fmt.Errorf("ort: free %s name %d: %w", kind, i, err)
		}
		names[i] = name

		var typeInfo *C.OrtTypeInfo
		if err := statusErr(api, getTypeInfo(C.size_t(i), &typeInfo)); err != nil {
			return nil, nil, fmt.Errorf("ort: get %s type info %d: %w", kind, i, err)
		}
		shape, err := queryTensorShape(api, typeInfo)
		C.ort_release_type_info(api, typeInfo)
		if err != nil {
			return nil, nil, fmt.Errorf("ort: %s %d: %w", kind, i, err)
		}
		shapes[i] = shape
	}
	return names, shapes, nil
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
