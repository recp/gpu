# the backend's own kernels are USL, and in the tree as the PTX made of it, so
# no build needs a compiler for them: gpu-cuda-reduce-ptx writes it again
set(cudaKernelDir "${PROJECT_SOURCE_DIR}/src/backend/cuda/impl/kernels")
gpu_add_usl_fixtures(GPU_CUDA_REDUCE_ARTIFACTS ptx cuda-kernels
  "${cudaKernelDir}/reduce.usl"
  "${cudaKernelDir}/exchange.usl"
)

add_executable(gpu-cuda-reduce-ptx-tool EXCLUDE_FROM_ALL "${cudaKernelDir}/reduce_ptx.c")
if(TARGET us)
  target_link_libraries(gpu-cuda-reduce-ptx-tool PRIVATE us)
elseif(TARGET gpu_usl)
  target_link_libraries(gpu-cuda-reduce-ptx-tool PRIVATE gpu_usl)
endif()
set_target_properties(gpu-cuda-reduce-ptx-tool PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  C_EXTENSIONS NO
)

add_custom_target(gpu-cuda-reduce-ptx
  COMMAND gpu-cuda-reduce-ptx-tool ${GPU_CUDA_REDUCE_ARTIFACTS} "${cudaKernelDir}/reduce_ptx.inc"
  DEPENDS ${GPU_CUDA_REDUCE_ARTIFACTS}
  VERBATIM
)
