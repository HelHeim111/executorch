#include "iree_backend.h"
#include "iree_executor.h"

#include <cstdio>
#include <cstring>
#include <limits>
#include <new>

#include <executorch/runtime/backend/interface.h>

namespace executorch::backends::iree {

using executorch::runtime::ArrayRef;
using executorch::runtime::Backend;
using executorch::runtime::BackendExecutionContext;
using executorch::runtime::BackendInitContext;
using executorch::runtime::BackendInterface;
using executorch::runtime::CompileSpec;
using executorch::runtime::DelegateHandle;
using executorch::runtime::Error;
using executorch::runtime::EValue;
using executorch::runtime::FreeableBuffer;
using executorch::runtime::Result;
using executorch::runtime::Span;

using executorch::aten::DeviceType;
using executorch::aten::ScalarType;
using executorch::aten::Tensor;

namespace {

bool is_supported_tensor(const Tensor& tensor) {
  if (tensor.scalar_type() != ScalarType::Float ||
      tensor.device_type() != DeviceType::CPU || tensor.dim() != 2) {
    return false;
  }

  if (tensor.size(0) <= 0 || tensor.size(1) <= 0) {
    return false;
  }

  // Require a contiguous row-major matrix.
  if (tensor.dim_order()[0] != 0 || tensor.dim_order()[1] != 1 ||
      tensor.strides()[0] != tensor.size(1) || tensor.strides()[1] != 1) {
    return false;
  }

  const size_t rows = static_cast<size_t>(tensor.size(0));
  const size_t cols = static_cast<size_t>(tensor.size(1));

  if (rows > std::numeric_limits<size_t>::max() / sizeof(float) / cols) {
    return false;
  }

  return tensor.const_data_ptr<float>() != nullptr &&
      tensor.nbytes() == rows * cols * sizeof(float);
}

Error convert_status(iree_status_t status) {
  if (iree_status_is_ok(status)) {
    return Error::Ok;
  }

  iree_status_fprint(stderr, status);
  iree_status_ignore(status);

  return Error::Internal;
}

class IreeBackend final : public BackendInterface {
 public:
  bool is_available() const override {
    // The initial backend is built with the local-sync driver.
    return true;
  }

  Result<DelegateHandle*> init(
      BackendInitContext& context,
      FreeableBuffer* processed,
      ArrayRef<CompileSpec> compile_specs) const override {
    if (processed == nullptr || processed->data() == nullptr ||
        processed->size() == 0) {
      return Error::InvalidProgram;
    }

    if (!compile_specs.empty()) {
      return Error::NotSupported;
    }

    auto* allocator = context.get_runtime_allocator();

    // Preserve the VMFB for the entire executor lifetime.
    void* bytecode = allocator->allocate(processed->size(), 64);

    if (bytecode == nullptr) {
      return Error::MemoryAllocationFailed;
    }

    std::memcpy(bytecode, processed->data(), processed->size());

    // Allocate and construct the executor.
    auto* executor = allocator->allocateInstance<IreeExecutor>();

    if (executor == nullptr) {
      return Error::MemoryAllocationFailed;
    }

    new (executor) IreeExecutor();

    iree_status_t status = executor->initialize(
        iree_make_const_byte_span(bytecode, processed->size()));

    Error error = convert_status(status);

    if (error != Error::Ok) {
      executor->~IreeExecutor();
      return error;
    }

    std::fprintf(stderr, "[IREE] Delegate initialized\n");

    return static_cast<DelegateHandle*>(executor);
  }

  Error execute(
      BackendExecutionContext& /* context */,
      DelegateHandle* handle,
      Span<EValue*> args) const override {
    if (handle == nullptr) {
      return Error::DelegateInvalidHandle;
    }

    // Two input tensors and one output tensor.
    if (args.size() != 3) {
      return Error::InvalidArgument;
    }

    for (auto* arg : args) {
      if (arg == nullptr || !arg->isTensor()) {
        return Error::InvalidArgument;
      }
    }

    const auto a = args[0]->toTensor();
    const auto b = args[1]->toTensor();
    auto output = args[2]->toTensor();

    if (!is_supported_tensor(a) || !is_supported_tensor(b) ||
        !is_supported_tensor(output)) {
      return Error::NotSupported;
    }

    // Check matrix multiplication dimensions.
    if (a.size(1) != b.size(0) || output.size(0) != a.size(0) ||
        output.size(1) != b.size(1)) {
      return Error::InvalidArgument;
    }

    const iree_hal_dim_t a_shape[] = {
        static_cast<iree_hal_dim_t>(a.size(0)),
        static_cast<iree_hal_dim_t>(a.size(1)),
    };

    const iree_hal_dim_t b_shape[] = {
        static_cast<iree_hal_dim_t>(b.size(0)),
        static_cast<iree_hal_dim_t>(b.size(1)),
    };

    const iree_hal_dim_t output_shape[] = {
        static_cast<iree_hal_dim_t>(output.size(0)),
        static_cast<iree_hal_dim_t>(output.size(1)),
    };

    auto* executor = static_cast<IreeExecutor*>(handle);

    std::fprintf(stderr, "[IREE] Executing delegated operation\n");

    return convert_status(executor->execute(
        a.const_data_ptr<float>(),
        a_shape,
        b.const_data_ptr<float>(),
        b_shape,
        output.mutable_data_ptr<float>(),
        output_shape,
        output.nbytes()));
  }

  void destroy(DelegateHandle* handle) const override {
    if (handle != nullptr) {
      auto* executor = static_cast<IreeExecutor*>(handle);

      executor->~IreeExecutor();

      std::fprintf(stderr, "[IREE] Delegate destroyed\n");
    }
  }
};

} // namespace

// Called by external applications to register the IREE backend
// cppcheck-suppress unusedFunction
Error register_iree_backend() {
  static IreeBackend backend;

  return executorch::runtime::register_backend(
      Backend{"IreeBackend", &backend});
}

} // namespace executorch::backends::iree