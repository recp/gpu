# the CUDA backend over a driver of the tests' own: devices, links and streams
# in virtual time (fake_cuda.h). the backend loads it by the real one's name.
set(fakeDriverDir "${CMAKE_CURRENT_BINARY_DIR}/driver")

add_library(gpu-fake-cuda SHARED fake_cuda.c)
add_library(gpu-fake-nvml SHARED fake_nvml.c)
add_library(gpu-fake-nccl SHARED fake_nccl.c)
target_link_libraries(gpu-fake-nvml PRIVATE gpu-fake-cuda)
target_link_libraries(gpu-fake-nccl PRIVATE gpu-fake-cuda Threads::Threads)
target_include_directories(gpu-fake-nccl PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(gpu-fake-cuda PRIVATE Threads::Threads)

if(NOT APPLE)
  target_link_libraries(gpu-fake-cuda PRIVATE m)
endif()

set_target_properties(gpu-fake-cuda PROPERTIES OUTPUT_NAME cuda.so.1)
set_target_properties(gpu-fake-nvml PROPERTIES OUTPUT_NAME nvidia-ml.so.1)
set_target_properties(gpu-fake-nccl PROPERTIES OUTPUT_NAME nccl.so.2)
set_target_properties(gpu-fake-cuda gpu-fake-nvml gpu-fake-nccl PROPERTIES
  SUFFIX ""
  LIBRARY_OUTPUT_DIRECTORY "${fakeDriverDir}"
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  C_VISIBILITY_PRESET hidden
)
target_compile_options(gpu-fake-cuda PRIVATE -Wall -Wextra -Werror)
target_compile_options(gpu-fake-nvml PRIVATE -Wall -Wextra -Werror)
target_compile_options(gpu-fake-nccl PRIVATE -Wall -Wextra -Werror)

gpu_add_usl_fixtures(GPU_CUDA_GROUP_USL_FIXTURES ptx group
  "${CMAKE_CURRENT_SOURCE_DIR}/group.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/launch.usl"
  "${PROJECT_SOURCE_DIR}/benchmarks/device_group.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/group_submit.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/destroy.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/constants.usl"
)
set(GPU_USL_FIXTURE_TARGET_CAPS sm_80)
gpu_add_usl_fixtures(GPU_CUDA_TENSOR_MAP_USL_FIXTURES ptx group
  "${CMAKE_CURRENT_SOURCE_DIR}/tensor_map.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/tensor_map_packed.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/tensor_map_batch.usl"
)
unset(GPU_USL_FIXTURE_TARGET_CAPS)
add_custom_target(gpu-cuda-group-fixtures DEPENDS
  ${GPU_CUDA_GROUP_USL_FIXTURES}
  ${GPU_CUDA_TENSOR_MAP_USL_FIXTURES}
)

# gpu_add_fake_cuda_test(name source [fixture...])
function(gpu_add_fake_cuda_test name source)
  set(target "gpu-${name}-test")
  add_executable(${target} "${source}" group_test.c)
  add_dependencies(${target} gpu-cuda-group-fixtures gpu-fake-nvml gpu-fake-nccl)
  target_link_libraries(${target} PRIVATE gpu gpu-fake-cuda)
  set_target_properties(${target} PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
  )
  target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
  add_test(NAME ${name} COMMAND ${target} ${ARGN})
  set_tests_properties(${name} PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${fakeDriverDir};DYLD_LIBRARY_PATH=${fakeDriverDir}"
    LABELS "cuda;fake"
    TIMEOUT 60
  )
endfunction()

list(GET GPU_CUDA_GROUP_USL_FIXTURES 0 groupFixture)
list(GET GPU_CUDA_GROUP_USL_FIXTURES 1 launchFixture)
list(GET GPU_CUDA_GROUP_USL_FIXTURES 3 submitFixture)
list(GET GPU_CUDA_GROUP_USL_FIXTURES 4 destroyFixture)
list(GET GPU_CUDA_GROUP_USL_FIXTURES 5 constantsFixture)
gpu_add_fake_cuda_test(cuda-device-group device_group.c "${groupFixture}")
gpu_add_fake_cuda_test(cuda-group-submit group_submit.c "${submitFixture}")
target_link_libraries(gpu-cuda-group-submit-test PRIVATE Threads::Threads)
gpu_add_fake_cuda_test(cuda-launch launch.c "${launchFixture}")
target_link_libraries(gpu-cuda-launch-test PRIVATE Threads::Threads)
gpu_add_fake_cuda_test(cuda-upload upload.c "${launchFixture}")
target_link_libraries(gpu-cuda-upload-test PRIVATE Threads::Threads)
gpu_add_fake_cuda_test(cuda-destroy destroy.c "${destroyFixture}")
target_link_libraries(gpu-cuda-destroy-test PRIVATE Threads::Threads)
gpu_add_fake_cuda_test(cuda-constants constants.c "${constantsFixture}")
gpu_add_fake_cuda_test(cuda-tensor-map tensor_map.c ${GPU_CUDA_TENSOR_MAP_USL_FIXTURES})
gpu_add_fake_cuda_test(cuda-collective collective.c "${groupFixture}")
gpu_add_fake_cuda_test(cuda-world world.c)
target_link_libraries(gpu-cuda-world-test PRIVATE Threads::Threads)

# a library too old for it is as good as none
add_test(NAME cuda-world-alone COMMAND gpu-cuda-world-test)
set_tests_properties(cuda-world-alone PROPERTIES
  ENVIRONMENT "LD_LIBRARY_PATH=${fakeDriverDir};DYLD_LIBRARY_PATH=${fakeDriverDir};FAKE_NCCL_VERSION=20800"
  LABELS "cuda;fake"
  TIMEOUT 60
)

# the benchmark, by the fake driver's clock
list(GET GPU_CUDA_GROUP_USL_FIXTURES 2 benchFixture)
gpu_add_fake_cuda_test(cuda-bench bench.c "${benchFixture}")
target_sources(gpu-cuda-bench-test PRIVATE
  "${PROJECT_SOURCE_DIR}/benchmarks/bench.c"
  "${PROJECT_SOURCE_DIR}/benchmarks/device_group.c"
)
target_include_directories(gpu-cuda-bench-test PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(gpu-cuda-bench-test PRIVATE Threads::Threads)
set_target_properties(gpu-cuda-bench-test PROPERTIES C_EXTENSIONS YES)
set_source_files_properties("${PROJECT_SOURCE_DIR}/benchmarks/device_group.c" PROPERTIES
  COMPILE_DEFINITIONS "main=benchMain;bench_now=fakeCudaSeconds;GPUQueueWaitIdle=benchWaitIdle"
)
