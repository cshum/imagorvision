package ort

/*
#include <stdlib.h>
#include "ort_bridge.h"
*/
import "C"

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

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

	if s.closed || s.session == nil || s.memInfo == nil {
		return nil, ErrSessionClosed
	}

	api := s.api

	var runOpts *C.OrtRunOptions
	if ctx.Done() != nil {
		if err := statusErr(api, C.ort_create_run_options(api, &runOpts)); err != nil {
			return nil, fmt.Errorf("ort: create run options: %w", err)
		}
		defer C.ort_release_run_options(api, runOpts)
	}

	// Unpin runs last (LIFO) so pinned Go buffers stay valid until all OrtValues are released.
	var pinner runtime.Pinner
	defer pinner.Unpin()

	inNamePtrs := make([]*C.char, len(inputs))
	inValPtrs := make([]*C.OrtValue, len(inputs))
	outNamePtrs := make([]*C.char, len(outputNames))
	outValPtrs := make([]*C.OrtValue, len(outputNames))
	defer func() {
		for _, v := range outValPtrs {
			if v != nil {
				C.ort_release_value(api, v)
			}
		}
		for _, p := range outNamePtrs {
			if p != nil {
				C.free(unsafe.Pointer(p))
			}
		}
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
	}()

	var zeroWord int64
	zeroPinned := false

	for i, in := range inputs {
		inNamePtrs[i] = C.CString(in.Name)
		pinner.Pin(&in.Shape[0])

		var (
			dataPtr   unsafe.Pointer
			dataBytes C.size_t
		)
		if elemCounts[i] == 0 {
			if !zeroPinned {
				pinner.Pin(&zeroWord)
				zeroPinned = true
			}
			dataPtr = unsafe.Pointer(&zeroWord)
		} else if elemTypes[i] == C.ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
			pinner.Pin(&in.Float32[0])
			dataPtr = unsafe.Pointer(&in.Float32[0])
			dataBytes = C.size_t(elemCounts[i]) * C.size_t(unsafe.Sizeof(C.float(0)))
		} else {
			pinner.Pin(&in.Int64[0])
			dataPtr = unsafe.Pointer(&in.Int64[0])
			dataBytes = C.size_t(elemCounts[i]) * C.size_t(unsafe.Sizeof(C.int64_t(0)))
		}

		var ortVal *C.OrtValue
		err := statusErr(api, C.ort_create_tensor_with_data(
			api,
			s.memInfo,
			dataPtr,
			dataBytes,
			(*C.int64_t)(unsafe.Pointer(&in.Shape[0])),
			C.size_t(len(in.Shape)),
			elemTypes[i],
			&ortVal,
		))
		if err != nil {
			return nil, fmt.Errorf("ort: create input tensor %q: %w", in.Name, err)
		}
		inValPtrs[i] = ortVal
	}

	for i, name := range outputNames {
		outNamePtrs[i] = C.CString(name)
	}

	// Synchronize context cancellation with runOpts lifetime so ReleaseRunOptions
	// never races with RunOptionsSetTerminate.
	var (
		termMu     sync.Mutex
		finished   bool
		stopCancel func() bool
		cancelDone chan struct{}
	)
	if runOpts != nil {
		cancelDone = make(chan struct{})
		stopCancel = context.AfterFunc(ctx, func() {
			defer close(cancelDone)
			termMu.Lock()
			if !finished {
				_ = statusErr(api, C.ort_run_options_set_terminate(api, runOpts))
			}
			termMu.Unlock()
		})
	}

	runErr := statusErr(api, C.ort_run(
		api,
		s.session,
		runOpts,
		(**C.char)(unsafe.Pointer(&inNamePtrs[0])),
		(**C.OrtValue)(unsafe.Pointer(&inValPtrs[0])),
		C.size_t(len(inputs)),
		(**C.char)(unsafe.Pointer(&outNamePtrs[0])),
		C.size_t(len(outputNames)),
		(**C.OrtValue)(unsafe.Pointer(&outValPtrs[0])),
	))

	if stopCancel != nil {
		termMu.Lock()
		finished = true
		termMu.Unlock()
		if !stopCancel() {
			<-cancelDone
		}
	}

	runtime.KeepAlive(inputs)

	if runErr != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, fmt.Errorf("ort: run terminated (%w): %v", ctxErr, runErr)
		}
		return nil, fmt.Errorf("ort: run: %w", runErr)
	}

	results := make([]Tensor, len(outputNames))
	for i, name := range outputNames {
		t, err := extractOutputTensor(api, name, outValPtrs[i])
		if err != nil {
			return nil, err
		}
		results[i] = t
	}
	return results, nil
}
