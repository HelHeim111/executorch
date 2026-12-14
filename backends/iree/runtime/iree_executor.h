#pragma once

#include <cstddef>

#include "iree/runtime/api.h"

namespace executorch::backends::iree {

class IreeExecutor {
 public:
  IreeExecutor() = default;
  ~IreeExecutor();

  IreeExecutor(const IreeExecutor&) = delete;
  IreeExecutor& operator=(const IreeExecutor&) = delete;

  iree_status_t initialize(iree_const_byte_span_t bytecode);

  iree_status_t execute(
      const float* a,
      const iree_hal_dim_t a_shape[2],
      const float* b,
      const iree_hal_dim_t b_shape[2],
      float* output,
      const iree_hal_dim_t output_shape[2],
      size_t output_bytes);

 private:
  iree_runtime_instance_t* instance_ = nullptr;
  iree_runtime_session_t* session_ = nullptr;

  bool initialized_ = false;
};

} // namespace executorch::backends::iree