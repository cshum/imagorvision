package ort

/*
#cgo pkg-config: libonnxruntime
#include <stdlib.h>
#include "ort_bridge.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

// ErrSessionClosed is returned when Run is called on a closed Session.
var ErrSessionClosed = errors.New("ort: session is closed")

var (
	envMu       sync.Mutex
	globalAPI   *C.OrtApi
	globalEnv   *C.OrtEnv
	envRefCount int
)

func acquireEnv() (*C.OrtApi, *C.OrtEnv, error) {
	envMu.Lock()
	defer envMu.Unlock()

	if globalAPI == nil {
		api := C.ort_get_api()
		if api == nil {
			return nil, nil, errors.New("ort: failed to resolve ONNX Runtime C API")
		}
		globalAPI = api
	}
	if globalEnv == nil {
		logID := C.CString("imagorvision")
		defer C.free(unsafe.Pointer(logID))

		var env *C.OrtEnv
		if err := statusErr(globalAPI, C.ort_create_env(globalAPI, C.ORT_LOGGING_LEVEL_WARNING, logID, &env)); err != nil {
			return nil, nil, fmt.Errorf("ort: create env: %w", err)
		}
		globalEnv = env
	}
	envRefCount++
	return globalAPI, globalEnv, nil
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
