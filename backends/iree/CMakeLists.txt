add_library(
  iree_backend STATIC runtime/iree_backend.cpp runtime/iree_executor.cpp
)

target_include_directories(
  iree_backend PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/runtime"
)

target_compile_features(iree_backend PUBLIC cxx_std_17)

target_link_libraries(iree_backend PUBLIC executorch iree_runtime_runtime)
