#include "iree_executor.h"

namespace executorch::backends::iree {

IreeExecutor::~IreeExecutor() {
  iree_runtime_session_release(session_);
  iree_runtime_instance_release(instance_);
}

iree_status_t IreeExecutor::initialize(iree_const_byte_span_t bytecode) {
  if (instance_ != nullptr) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "Executor already initialized");
  }

  if (bytecode.data == nullptr || bytecode.data_length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "Empty VMFB payload");
  }

  // Create the runtime instance.
  iree_runtime_instance_options_t instance_options;

  iree_runtime_instance_options_initialize(&instance_options);

  iree_runtime_instance_options_use_all_available_drivers(&instance_options);

  IREE_RETURN_IF_ERROR(iree_runtime_instance_create(
      &instance_options, iree_allocator_system(), &instance_));

  // Create a synchronous CPU device.
  iree_hal_device_t* device = nullptr;

  IREE_RETURN_IF_ERROR(iree_runtime_instance_try_create_default_device(
      instance_, iree_make_cstring_view("local-sync"), &device));

  // Create the runtime session.
  iree_runtime_session_options_t session_options;

  iree_runtime_session_options_initialize(&session_options);

  iree_status_t status = iree_runtime_session_create_with_device(
      instance_, &session_options, device, iree_allocator_system(), &session_);

  iree_hal_device_release(device);

  IREE_RETURN_IF_ERROR(status);

  // Load the VMFB directly from memory.
  IREE_RETURN_IF_ERROR(iree_runtime_session_append_bytecode_module_from_memory(
      session_, bytecode, iree_allocator_null()));

  initialized_ = true;

  return iree_ok_status();
}

static iree_status_t append_input(
    iree_runtime_session_t* session,
    iree_runtime_call_t* call,
    const float* data,
    const iree_hal_dim_t shape[2]) {
  const size_t byte_length = shape[0] * shape[1] * sizeof(float);

  iree_hal_buffer_params_t params{};

  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;

  iree_hal_buffer_view_t* view = nullptr;

  IREE_RETURN_IF_ERROR(iree_hal_buffer_view_allocate_buffer_copy(
      iree_runtime_session_device(session),
      iree_runtime_session_device_allocator(session),
      2,
      shape,
      IREE_HAL_ELEMENT_TYPE_FLOAT_32,
      IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
      params,
      iree_make_const_byte_span(data, byte_length),
      &view));

  iree_status_t status =
      iree_runtime_call_inputs_push_back_buffer_view(call, view);

  iree_hal_buffer_view_release(view);

  return status;
}

iree_status_t IreeExecutor::execute(
    const float* a,
    const iree_hal_dim_t a_shape[2],
    const float* b,
    const iree_hal_dim_t b_shape[2],
    float* output,
    const iree_hal_dim_t output_shape[2],
    size_t output_bytes) {
  if (!initialized_) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION, "Executor not initialized");
  }

  // Initialize the compiled function call.
  iree_runtime_call_t call{};

  IREE_RETURN_IF_ERROR(iree_runtime_call_initialize_by_name(
      session_, iree_make_cstring_view("iree_delegate.main"), &call));

  // Transfer both input matrices to IREE.
  iree_status_t status = append_input(session_, &call, a, a_shape);

  if (iree_status_is_ok(status)) {
    status = append_input(session_, &call, b, b_shape);
  }

  // Execute the compiled function synchronously.
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_invoke(&call, 0);
  }

  // Retrieve the result.
  iree_hal_buffer_view_t* result = nullptr;

  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_outputs_pop_front_buffer_view(&call, &result);
  }

  // Verify the output metadata before copying.
  if (iree_status_is_ok(status)) {
    if (iree_hal_buffer_view_element_type(result) !=
            IREE_HAL_ELEMENT_TYPE_FLOAT_32 ||
        iree_hal_buffer_view_encoding_type(result) !=
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR ||
        iree_hal_buffer_view_shape_rank(result) != 2 ||
        iree_hal_buffer_view_shape_dim(result, 0) != output_shape[0] ||
        iree_hal_buffer_view_shape_dim(result, 1) != output_shape[1] ||
        iree_hal_buffer_view_byte_length(result) != output_bytes) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT, "Unexpected output tensor metadata");
    }
  }

  // Copy the result into caller-provided memory.
  if (iree_status_is_ok(status)) {
    status = iree_hal_device_transfer_d2h(
        iree_runtime_session_device(session_),
        iree_hal_buffer_view_buffer(result),
        0,
        output,
        output_bytes,
        0,
        iree_infinite_timeout());
  }

  // Release resources associated with this invocation.
  iree_hal_buffer_view_release(result);

  iree_runtime_call_deinitialize(&call);

  return status;
}

} // namespace executorch::backends::iree