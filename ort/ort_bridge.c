#include "ort_bridge.h"

const OrtApi* ort_get_api(void) {
    const OrtApiBase* base = OrtGetApiBase();
    if (base == NULL) {
        return NULL;
    }
    return base->GetApi(ORT_API_VERSION);
}

const char* ort_status_message(const OrtApi* api, const OrtStatus* status) {
    return api->GetErrorMessage(status);
}

void ort_release_status(const OrtApi* api, OrtStatus* status) {
    if (status != NULL) {
        api->ReleaseStatus(status);
    }
}

OrtStatus* ort_create_env(const OrtApi* api, OrtLoggingLevel level, const char* logid, OrtEnv** out) {
    return api->CreateEnv(level, logid, out);
}

void ort_release_env(const OrtApi* api, OrtEnv* env) {
    if (env != NULL) {
        api->ReleaseEnv(env);
    }
}

OrtStatus* ort_create_session_options(const OrtApi* api, OrtSessionOptions** out) {
    return api->CreateSessionOptions(out);
}

void ort_release_session_options(const OrtApi* api, OrtSessionOptions* opts) {
    if (opts != NULL) {
        api->ReleaseSessionOptions(opts);
    }
}

OrtStatus* ort_set_intra_op_num_threads(const OrtApi* api, OrtSessionOptions* opts, int threads) {
    return api->SetIntraOpNumThreads(opts, threads);
}

OrtStatus* ort_set_inter_op_num_threads(const OrtApi* api, OrtSessionOptions* opts, int threads) {
    return api->SetInterOpNumThreads(opts, threads);
}

OrtStatus* ort_set_session_graph_optimization_level(const OrtApi* api, OrtSessionOptions* opts, GraphOptimizationLevel level) {
    return api->SetSessionGraphOptimizationLevel(opts, level);
}

OrtStatus* ort_create_session(const OrtApi* api, const OrtEnv* env, const char* model_path, const OrtSessionOptions* opts, OrtSession** out) {
    return api->CreateSession(env, model_path, opts, out);
}

OrtStatus* ort_create_session_from_array(const OrtApi* api, const OrtEnv* env, const void* model_data, size_t model_data_len, const OrtSessionOptions* opts, OrtSession** out) {
    return api->CreateSessionFromArray(env, model_data, model_data_len, opts, out);
}

void ort_release_session(const OrtApi* api, OrtSession* session) {
    if (session != NULL) {
        api->ReleaseSession(session);
    }
}

OrtStatus* ort_session_get_input_count(const OrtApi* api, const OrtSession* session, size_t* out) {
    return api->SessionGetInputCount(session, out);
}

OrtStatus* ort_session_get_output_count(const OrtApi* api, const OrtSession* session, size_t* out) {
    return api->SessionGetOutputCount(session, out);
}

OrtStatus* ort_session_get_input_name(const OrtApi* api, const OrtSession* session, size_t index, OrtAllocator* allocator, char** out) {
    return api->SessionGetInputName(session, index, allocator, out);
}

OrtStatus* ort_session_get_output_name(const OrtApi* api, const OrtSession* session, size_t index, OrtAllocator* allocator, char** out) {
    return api->SessionGetOutputName(session, index, allocator, out);
}

OrtStatus* ort_session_get_input_type_info(const OrtApi* api, const OrtSession* session, size_t index, OrtTypeInfo** out) {
    return api->SessionGetInputTypeInfo(session, index, out);
}

OrtStatus* ort_session_get_output_type_info(const OrtApi* api, const OrtSession* session, size_t index, OrtTypeInfo** out) {
    return api->SessionGetOutputTypeInfo(session, index, out);
}

void ort_release_type_info(const OrtApi* api, OrtTypeInfo* info) {
    if (info != NULL) {
        api->ReleaseTypeInfo(info);
    }
}

OrtStatus* ort_cast_type_info_to_tensor_info(const OrtApi* api, const OrtTypeInfo* info, const OrtTensorTypeAndShapeInfo** out) {
    return api->CastTypeInfoToTensorInfo(info, out);
}

OrtStatus* ort_get_allocator_with_default_options(const OrtApi* api, OrtAllocator** out) {
    return api->GetAllocatorWithDefaultOptions(out);
}

OrtStatus* ort_allocator_free(const OrtApi* api, OrtAllocator* allocator, void* ptr) {
    return api->AllocatorFree(allocator, ptr);
}

OrtStatus* ort_create_cpu_memory_info(const OrtApi* api, OrtMemoryInfo** out) {
    return api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, out);
}

void ort_release_memory_info(const OrtApi* api, OrtMemoryInfo* info) {
    if (info != NULL) {
        api->ReleaseMemoryInfo(info);
    }
}

OrtStatus* ort_create_tensor_with_data(
    const OrtApi* api,
    const OrtMemoryInfo* mem_info,
    void* data,
    size_t data_len,
    const int64_t* shape,
    size_t shape_len,
    ONNXTensorElementDataType elem_type,
    OrtValue** out) {
    return api->CreateTensorWithDataAsOrtValue(mem_info, data, data_len, shape, shape_len, elem_type, out);
}

void ort_release_value(const OrtApi* api, OrtValue* val) {
    if (val != NULL) {
        api->ReleaseValue(val);
    }
}

OrtStatus* ort_create_run_options(const OrtApi* api, OrtRunOptions** out) {
    return api->CreateRunOptions(out);
}

void ort_release_run_options(const OrtApi* api, OrtRunOptions* opts) {
    if (opts != NULL) {
        api->ReleaseRunOptions(opts);
    }
}

OrtStatus* ort_run_options_set_terminate(const OrtApi* api, OrtRunOptions* opts) {
    return api->RunOptionsSetTerminate(opts);
}

OrtStatus* ort_run(
    const OrtApi* api,
    OrtSession* session,
    const OrtRunOptions* run_opts,
    const char* const* input_names,
    const OrtValue* const* inputs,
    size_t input_len,
    const char* const* output_names,
    size_t output_len,
    OrtValue** outputs) {
    return api->Run(session, run_opts, input_names, inputs, input_len, output_names, output_len, outputs);
}

OrtStatus* ort_get_tensor_type_and_shape(const OrtApi* api, const OrtValue* val, OrtTensorTypeAndShapeInfo** out) {
    return api->GetTensorTypeAndShape(val, out);
}

void ort_release_tensor_type_and_shape_info(const OrtApi* api, OrtTensorTypeAndShapeInfo* info) {
    if (info != NULL) {
        api->ReleaseTensorTypeAndShapeInfo(info);
    }
}

OrtStatus* ort_get_tensor_element_type(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType* out) {
    return api->GetTensorElementType(info, out);
}

OrtStatus* ort_get_dimensions_count(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, size_t* out) {
    return api->GetDimensionsCount(info, out);
}

OrtStatus* ort_get_dimensions(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t dim_count) {
    return api->GetDimensions(info, dims, dim_count);
}

OrtStatus* ort_get_tensor_mutable_data(const OrtApi* api, OrtValue* val, void** out) {
    return api->GetTensorMutableData(val, out);
}
