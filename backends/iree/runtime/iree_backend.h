#pragma once

#include <executorch/runtime/core/error.h>

namespace executorch::backends::iree {

executorch::runtime::Error register_iree_backend();

} // namespace executorch::backends::iree