#ifndef IMAGORVISION_ORT_BRIDGE_H
#define IMAGORVISION_ORT_BRIDGE_H

#include <onnxruntime_c_api.h>
#include <stddef.h>
#include <stdint.h>

const OrtApi* ort_get_api(void);
const char* ort_status_message(const OrtApi* api, const OrtStatus* status);
void ort_release_status(const OrtApi* api, OrtStatus* status);

OrtStatus* ort_create_env(const OrtApi* api, OrtLoggingLevel level, const char* logid, OrtEnv** out);
void ort_release_env(const OrtApi* api, OrtEnv* env);

OrtStatus* ort_create_session_options(const OrtApi* api, OrtSessionOptions** out);
void ort_release_session_options(const OrtApi* api, OrtSessionOptions* opts);
OrtStatus* ort_set_intra_op_num_threads(const OrtApi* api, OrtSessionOptions* opts, int threads);
OrtStatus* ort_set_inter_op_num_threads(const OrtApi* api, OrtSessionOptions* opts, int threads);
OrtStatus* ort_set_session_graph_optimization_level(const OrtApi* api, OrtSessionOptions* opts, GraphOptimizationLevel level);

OrtStatus* ort_create_session(const OrtApi* api, const OrtEnv* env, const char* model_path, const OrtSessionOptions* opts, OrtSession** out);
OrtStatus* ort_create_session_from_array(const OrtApi* api, const OrtEnv* env, const void* model_data, size_t model_data_len, const OrtSessionOptions* opts, OrtSession** out);
void ort_release_session(const OrtApi* api, OrtSession* session);

OrtStatus* ort_session_get_input_count(const OrtApi* api, const OrtSession* session, size_t* out);
OrtStatus* ort_session_get_output_count(const OrtApi* api, const OrtSession* session, size_t* out);
OrtStatus* ort_session_get_input_name(const OrtApi* api, const OrtSession* session, size_t index, OrtAllocator* allocator, char** out);
OrtStatus* ort_session_get_output_name(const OrtApi* api, const OrtSession* session, size_t index, OrtAllocator* allocator, char** out);
OrtStatus* ort_session_get_input_type_info(const OrtApi* api, const OrtSession* session, size_t index, OrtTypeInfo** out);
OrtStatus* ort_session_get_output_type_info(const OrtApi* api, const OrtSession* session, size_t index, OrtTypeInfo** out);
void ort_release_type_info(const OrtApi* api, OrtTypeInfo* info);
OrtStatus* ort_cast_type_info_to_tensor_info(const OrtApi* api, const OrtTypeInfo* info, const OrtTensorTypeAndShapeInfo** out);

OrtStatus* ort_get_allocator_with_default_options(const OrtApi* api, OrtAllocator** out);
OrtStatus* ort_allocator_free(const OrtApi* api, OrtAllocator* allocator, void* ptr);

OrtStatus* ort_create_cpu_memory_info(const OrtApi* api, OrtMemoryInfo** out);
void ort_release_memory_info(const OrtApi* api, OrtMemoryInfo* info);

OrtStatus* ort_create_tensor_with_data(
    const OrtApi* api,
    const OrtMemoryInfo* mem_info,
    void* data,
    size_t data_len,
    const int64_t* shape,
    size_t shape_len,
    ONNXTensorElementDataType elem_type,
    OrtValue** out);
void ort_release_value(const OrtApi* api, OrtValue* val);

OrtStatus* ort_create_run_options(const OrtApi* api, OrtRunOptions** out);
void ort_release_run_options(const OrtApi* api, OrtRunOptions* opts);
OrtStatus* ort_run_options_set_terminate(const OrtApi* api, OrtRunOptions* opts);

OrtStatus* ort_run(
    const OrtApi* api,
    OrtSession* session,
    const OrtRunOptions* run_opts,
    const char* const* input_names,
    const OrtValue* const* inputs,
    size_t input_len,
    const char* const* output_names,
    size_t output_len,
    OrtValue** outputs);

OrtStatus* ort_get_tensor_type_and_shape(const OrtApi* api, const OrtValue* val, OrtTensorTypeAndShapeInfo** out);
void ort_release_tensor_type_and_shape_info(const OrtApi* api, OrtTensorTypeAndShapeInfo* info);
OrtStatus* ort_get_tensor_element_type(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType* out);
OrtStatus* ort_get_dimensions_count(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, size_t* out);
OrtStatus* ort_get_dimensions(const OrtApi* api, const OrtTensorTypeAndShapeInfo* info, int64_t* dims, size_t dim_count);
OrtStatus* ort_get_tensor_mutable_data(const OrtApi* api, OrtValue* val, void** out);

#endif
