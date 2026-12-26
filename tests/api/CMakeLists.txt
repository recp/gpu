# the plans of collectives need no device
add_executable(gpu-collective-plan-test collective_plan.c)
target_include_directories(gpu-collective-plan-test PRIVATE "${PROJECT_SOURCE_DIR}/include")
target_compile_definitions(gpu-collective-plan-test PRIVATE GPU_STATIC)
set_target_properties(gpu-collective-plan-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(NOT MSVC)
  target_compile_options(gpu-collective-plan-test PRIVATE -Wall -Wextra -Werror)
endif()
add_test(NAME api-collective-plan COMMAND gpu-collective-plan-test)
set_tests_properties(api-collective-plan PROPERTIES LABELS "collective" TIMEOUT 60)

if(GPU_BUILD_VULKAN AND UNIX AND NOT EMSCRIPTEN AND NOT BUILD_SHARED_LIBS)
  gpu_add_usl_fixtures(GPU_VULKAN_F16_FIXTURES webgpu api-vulkan-f16
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan_io16.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan_f16_compute.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan_f32.usl")
  add_custom_target(gpu-vulkan-f16-fixtures DEPENDS ${GPU_VULKAN_F16_FIXTURES})

  add_executable(gpu-vulkan-features-test vulkan_features.c runner.c)
  add_dependencies(gpu-vulkan-features-test gpu-vulkan-f16-fixtures)

  set_target_properties(gpu-vulkan-features-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_compile_options(gpu-vulkan-features-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)

  target_link_libraries(gpu-vulkan-features-test PRIVATE gpu Vulkan::Vulkan ${CMAKE_DL_LIBS})

  foreach(mode plain f16)
    add_test(NAME api-vulkan-features-${mode}
      COMMAND gpu-vulkan-features-test ${mode} ${GPU_VULKAN_F16_FIXTURES})
    set_tests_properties(api-vulkan-features-${mode} PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "vulkan;features" TIMEOUT 20)
  endforeach()

  # hit objects and cooperative vectors, on an adapter that seems to have them
  set(GPU_USL_FIXTURE_TARGET_CAPS vulkan1_3,ray_tracing_pipeline)
  gpu_add_usl_fixtures(GPU_VULKAN_UNITS_FIXTURES vulkan api-vulkan-units
    "${CMAKE_CURRENT_SOURCE_DIR}/matrix_vector.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/vulkan_reorder.usl")
  unset(GPU_USL_FIXTURE_TARGET_CAPS)

  add_executable(gpu-vulkan-shader-units-test vulkan_shader_units.c runner.c ${GPU_VULKAN_UNITS_FIXTURES})

  set_target_properties(gpu-vulkan-shader-units-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_compile_options(gpu-vulkan-shader-units-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)

  target_link_libraries(gpu-vulkan-shader-units-test PRIVATE gpu Vulkan::Vulkan ${CMAKE_DL_LIBS})

  foreach(mode moves still partial)
    add_test(NAME api-vulkan-shader-units-${mode}
      COMMAND gpu-vulkan-shader-units-test ${mode} ${GPU_VULKAN_UNITS_FIXTURES})
    set_tests_properties(api-vulkan-shader-units-${mode} PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "vulkan;features;ray" TIMEOUT 20)
  endforeach()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  gpu_add_usl_fixtures(GPU_HOST_GROUP_FIXTURE metal api-host-group
    "${CMAKE_CURRENT_SOURCE_DIR}/compute.usl")
  add_executable(gpu-metal-host-group-test metal_host_group.m ${GPU_HOST_GROUP_FIXTURE})
  target_compile_options(gpu-metal-host-group-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(gpu-metal-host-group-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-host-group-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-host-group-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-host-group-${mode} COMMAND gpu-metal-host-group-test ${GPU_HOST_GROUP_FIXTURE})
    set_tests_properties(metal-host-group-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1"
      SKIP_RETURN_CODE 77 LABELS "buffer;residency" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()

  gpu_add_usl_fixtures(GPU_COMPUTE_SLOTS_FIXTURES metal api-compute-slots
    "${CMAKE_CURRENT_SOURCE_DIR}/metal_compute_slots.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/metal_compute_slots_sum.usl")
  add_executable(gpu-metal-compute-slots-test metal_compute_slots.m ${GPU_COMPUTE_SLOTS_FIXTURES})
  target_compile_options(gpu-metal-compute-slots-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(gpu-metal-compute-slots-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-compute-slots-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-compute-slots-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-compute-slots-${mode} COMMAND gpu-metal-compute-slots-test ${GPU_COMPUTE_SLOTS_FIXTURES})
    set_tests_properties(metal-compute-slots-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1"
      SKIP_RETURN_CODE 77 LABELS "buffer;residency" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()
  add_test(NAME metal-compute-slots-empty COMMAND gpu-metal-compute-slots-test ${GPU_COMPUTE_SLOTS_FIXTURES})
  set_tests_properties(metal-compute-slots-empty PROPERTIES
    ENVIRONMENT "GPU_METAL_MODE=metal4" SKIP_RETURN_CODE 77 LABELS "buffer;residency" TIMEOUT 30 RUN_SERIAL TRUE)

  add_executable(gpu-metal-uploader-ready-test metal_uploader_ready.m)
  target_compile_options(gpu-metal-uploader-ready-test PRIVATE -UNDEBUG)
  target_link_libraries(gpu-metal-uploader-ready-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-uploader-ready-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-uploader-ready-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-uploader-ready-${mode} COMMAND gpu-metal-uploader-ready-test)
    set_tests_properties(metal-uploader-ready-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1;MTL_SHADER_VALIDATION=1"
      SKIP_RETURN_CODE 77 LABELS "upload;ordering" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()
endif()

if(UNIX AND NOT EMSCRIPTEN)
  add_executable(gpu-frame-feedback-test
    frame_feedback.c
    "${PROJECT_SOURCE_DIR}/src/api/frame_feedback.c"
  )

  target_include_directories(gpu-frame-feedback-test PRIVATE "${PROJECT_SOURCE_DIR}/include")
  target_link_libraries(gpu-frame-feedback-test PRIVATE Threads::Threads)
  set_target_properties(gpu-frame-feedback-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_compile_options(gpu-frame-feedback-test PRIVATE -Wall -Wextra -Werror)

  add_test(NAME api-frame-feedback COMMAND gpu-frame-feedback-test)
  set_tests_properties(api-frame-feedback PROPERTIES LABELS "frame-feedback;threading" TIMEOUT 20)
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  set(GPU_USL_FIXTURE_TARGET_CAPS framebuffer_fetch)
  gpu_add_usl_fixtures(GPU_TILE_FIXTURE metal api-tile
    "${CMAKE_CURRENT_SOURCE_DIR}/tile_shader.usl"
  )
  gpu_add_usl_fixtures(GPU_TILE_RESOURCE_FIXTURE metal api-tile-resources
    "${CMAKE_CURRENT_SOURCE_DIR}/tile_resources.usl"
  )
  set(GPU_USL_FIXTURE_TARGET_CAPS framebuffer_fetch,descriptor_indexing)
  gpu_add_usl_fixtures(GPU_TILE_ARRAY_FIXTURE metal api-tile-arrays
    "${CMAKE_CURRENT_SOURCE_DIR}/tile_array_resources.usl"
  )
  set(GPU_USL_FIXTURE_TARGET_CAPS imageblock)
  gpu_add_usl_fixtures(GPU_IMAGEBLOCK_FIXTURE metal api-imageblock
    "${CMAKE_CURRENT_SOURCE_DIR}/imageblock_shader.usl"
  )
  set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader)
  gpu_add_usl_fixtures(GPU_TILE_KERNEL_FIXTURE metal api-tile-kernel
    "${CMAKE_CURRENT_SOURCE_DIR}/tile_kernel.usl"
  )
  unset(GPU_USL_FIXTURE_TARGET_CAPS)

  add_executable(gpu-metal-tile-test metal_tile.m
    ${GPU_TILE_FIXTURE} ${GPU_IMAGEBLOCK_FIXTURE} ${GPU_TILE_RESOURCE_FIXTURE} ${GPU_TILE_ARRAY_FIXTURE})

  target_link_libraries(gpu-metal-tile-test PRIVATE gpu)
  target_compile_options(gpu-metal-tile-test PRIVATE -fobjc-arc)
  gpu_link_apple_framework(gpu-metal-tile-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-tile-${mode}
      COMMAND gpu-metal-tile-test ${GPU_TILE_FIXTURE} ${GPU_IMAGEBLOCK_FIXTURE} ${GPU_TILE_RESOURCE_FIXTURE} ${GPU_TILE_ARRAY_FIXTURE})
    set_tests_properties(metal-tile-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "tile;imageblock" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()

  add_executable(gpu-metal-tile-kernel-test metal_tile_kernel.m ${GPU_TILE_KERNEL_FIXTURE})

  target_link_libraries(gpu-metal-tile-kernel-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-tile-kernel-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-tile-kernel-test Metal "${GPU_FRAMEWORK_METAL}")

  foreach(mode classic metal4)
    add_test(NAME metal-tile-kernel-${mode}
      COMMAND gpu-metal-tile-kernel-test ${GPU_TILE_KERNEL_FIXTURE})
    set_tests_properties(metal-tile-kernel-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "tile;imageblock;kernel" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(gpu-metal-uploader-layout-test metal_uploader.m)

  target_link_libraries(gpu-metal-uploader-layout-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-uploader-layout-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-uploader-layout-${mode} COMMAND gpu-metal-uploader-layout-test)
    set_tests_properties(metal-uploader-layout-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "upload;layout" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()
endif()

if((GPU_BUILD_METAL OR GPU_BUILD_VULKAN OR GPU_BUILD_DX12 OR GPU_BUILD_WEBGPU)
   AND NOT EMSCRIPTEN)
  add_executable(gpu-transient-attachments-test
    transient_attachments.c
    runner.c
  )
  set_target_properties(gpu-transient-attachments-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  gpu_enable_c11_atomics(gpu-transient-attachments-test)

  target_link_libraries(gpu-transient-attachments-test PRIVATE gpu)

  if(GPU_BUILD_METAL)
    set_source_files_properties(transient_attachments.c PROPERTIES LANGUAGE OBJC)
    target_compile_definitions(gpu-transient-attachments-test PRIVATE GPU_TEST_METAL_TRANSIENT=1)
    gpu_link_apple_framework(gpu-transient-attachments-test Metal "${GPU_FRAMEWORK_METAL}")
    gpu_link_apple_framework(gpu-transient-attachments-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

    foreach(mode classic metal4)
      add_test(NAME transient-attachments-${mode} COMMAND gpu-transient-attachments-test)
      set_tests_properties(transient-attachments-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1" TIMEOUT 20)
    endforeach()
  else()
    add_test(NAME transient-attachments COMMAND gpu-transient-attachments-test)
    set_tests_properties(transient-attachments PROPERTIES TIMEOUT 20)
  endif()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  set(GPU_USL_FIXTURE_TARGET_CAPS framebuffer_fetch)
  gpu_add_usl_fixtures(GPU_FRAMEBUFFER_FETCH_FIXTURE metal api-framebuffer-fetch
    "${CMAKE_CURRENT_SOURCE_DIR}/framebuffer_fetch.usl"
  )
  unset(GPU_USL_FIXTURE_TARGET_CAPS)

  add_executable(gpu-metal-framebuffer-fetch-test
    metal_framebuffer_fetch.m
    ${GPU_FRAMEBUFFER_FETCH_FIXTURE}
  )

  target_link_libraries(gpu-metal-framebuffer-fetch-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-framebuffer-fetch-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-framebuffer-fetch-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  foreach(mode classic metal4)
    add_test(NAME metal-framebuffer-fetch-${mode}
      COMMAND gpu-metal-framebuffer-fetch-test ${GPU_FRAMEBUFFER_FETCH_FIXTURE})
    set_tests_properties(metal-framebuffer-fetch-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "framebuffer-fetch" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()

  add_executable(gpu-metal-swapchain-test metal_swapchain.m apple_window.m)
  target_link_libraries(gpu-metal-swapchain-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-swapchain-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-metal-swapchain-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-swapchain-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-swapchain-test QuartzCore "${GPU_FRAMEWORK_QUARTZCORE}")

  add_test(NAME metal-swapchain-classic COMMAND gpu-metal-swapchain-test)
  add_test(NAME metal-swapchain-metal4 COMMAND gpu-metal-swapchain-test)
  set_tests_properties(metal-swapchain-classic PROPERTIES
    ENVIRONMENT "GPU_METAL_MODE=classic" TIMEOUT 20)
  set_tests_properties(metal-swapchain-metal4 PROPERTIES
    ENVIRONMENT "GPU_METAL_MODE=metal4" TIMEOUT 20)

  foreach(mode classic metal4)
    add_test(NAME metal-swapchain-onscreen-${mode} COMMAND gpu-metal-swapchain-test)
    set_tests_properties(metal-swapchain-onscreen-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_SWAPCHAIN_ONSCREEN=1"
      SKIP_RETURN_CODE 77 LABELS "onscreen" TIMEOUT 20 RUN_SERIAL TRUE)
  endforeach()

  add_executable(gpu-metal-pdf-support-test metal_pdf_support.m)
  target_link_libraries(gpu-metal-pdf-support-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-pdf-support-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-metal-pdf-support-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-pdf-support-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")

  add_test(NAME metal-pdf-support-classic COMMAND gpu-metal-pdf-support-test)
  set_tests_properties(metal-pdf-support-classic PROPERTIES
    ENVIRONMENT "GPU_METAL_MODE=classic" SKIP_RETURN_CODE 77 TIMEOUT 20)
  add_test(NAME metal-pdf-support-metal4 COMMAND gpu-metal-pdf-support-test)
  set_tests_properties(metal-pdf-support-metal4 PROPERTIES
    ENVIRONMENT "GPU_METAL_MODE=metal4" SKIP_RETURN_CODE 77 TIMEOUT 20)

  foreach(mode IN ITEMS classic metal4)
    add_test(NAME metal-uploader-odd-${mode} COMMAND gpu-metal-pdf-support-test)
    set_tests_properties(metal-uploader-odd-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_PDF_UPLOAD_ONLY=1;GPU_PDF_UPLOAD_ODD=1"
      LABELS "upload;ordering" SKIP_RETURN_CODE 77 TIMEOUT 20)
  endforeach()
endif()

add_executable(gpu-constant-lookup-test
  constants_lookup.c
  ${PROJECT_SOURCE_DIR}/src/api/constants.c
)

target_include_directories(gpu-constant-lookup-test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
)

target_compile_definitions(gpu-constant-lookup-test PRIVATE
  GPU_STATIC
  calloc=constantTestCalloc
  free=constantTestFree
)

if(TARGET us)
  target_link_libraries(gpu-constant-lookup-test PRIVATE us)
else()
  target_link_libraries(gpu-constant-lookup-test PRIVATE gpu_usl)
endif()

set_target_properties(gpu-constant-lookup-test PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  C_EXTENSIONS NO
)

if(NOT MSVC)
  target_compile_options(gpu-constant-lookup-test PRIVATE -Wall -Wextra -Werror)
endif()

add_test(NAME api-constant-lookup COMMAND gpu-constant-lookup-test)

# instances made on 8 threads at once as the process's first calls: the
# backend's one-time setup runs once (built with TSan, a race shows)
add_executable(gpu-instance-threads-test instance_threads.c)

target_link_libraries(gpu-instance-threads-test PRIVATE gpu)

if(NOT WIN32)
  find_package(Threads REQUIRED)
  target_link_libraries(gpu-instance-threads-test PRIVATE Threads::Threads)
endif()

set_target_properties(gpu-instance-threads-test PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  C_EXTENSIONS NO
)

if(NOT MSVC)
  target_compile_options(gpu-instance-threads-test PRIVATE -Wall -Wextra -Werror)
endif()

add_test(NAME api-instance-threads COMMAND gpu-instance-threads-test)
set_tests_properties(api-instance-threads PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

add_executable(gpu-pipeline-key-test
  pipeline_key.c
  ${PROJECT_SOURCE_DIR}/src/api/compile_pool.c
  ${PROJECT_SOURCE_DIR}/src/api/constants.c
  ${PROJECT_SOURCE_DIR}/src/api/pipeline_cache.c
)

target_include_directories(gpu-pipeline-key-test PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
)

target_compile_definitions(gpu-pipeline-key-test PRIVATE
  GPU_STATIC
  malloc=pipelineKeyTestAllocate
  free=pipelineKeyTestFree
)

target_link_libraries(gpu-pipeline-key-test PRIVATE gpu)

if(NOT WIN32)
  find_package(Threads REQUIRED)

  target_link_libraries(gpu-pipeline-key-test PRIVATE Threads::Threads)
endif()

if(TARGET us)
  target_link_libraries(gpu-pipeline-key-test PRIVATE us)
else()
  target_link_libraries(gpu-pipeline-key-test PRIVATE gpu_usl)
endif()

set_target_properties(gpu-pipeline-key-test PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED YES
  C_EXTENSIONS NO
)

gpu_enable_c11_atomics(gpu-pipeline-key-test)

if(NOT MSVC)
  target_compile_options(gpu-pipeline-key-test PRIVATE -Wall -Wextra -Werror)
endif()

add_test(NAME api-pipeline-key COMMAND gpu-pipeline-key-test)

if(GPU_BUILD_METAL)
  gpu_add_usl_fixtures(GPU_MATH_POLICY_FIXTURE metal api-math-policy
    "${CMAKE_CURRENT_SOURCE_DIR}/compute.usl"
  )

  add_executable(gpu-math-policy-test math_policy.c ${GPU_MATH_POLICY_FIXTURE})

  target_link_libraries(gpu-math-policy-test PRIVATE gpu)

  set_target_properties(gpu-math-policy-test PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
  )

  if(NOT MSVC)
    target_compile_options(gpu-math-policy-test PRIVATE -Wall -Wextra -Werror)
  endif()

  foreach(mode default strict relaxed fast-alias metal-strict backend-strict)
    set(strict 0)
    set(relaxed 0)
    set(fast 0)
    set(metalStrict 0)
    set(backendStrict 0)
    set(expected safe)

    if(mode STREQUAL "strict")
      set(strict 1)
    elseif(mode STREQUAL "relaxed")
      set(relaxed 1)
      set(expected relaxed)
    elseif(mode STREQUAL "fast-alias")
      set(fast 1)
      set(expected relaxed)
    elseif(mode STREQUAL "metal-strict")
      set(metalStrict 1)
      set(relaxed 1)
    elseif(mode STREQUAL "backend-strict")
      set(backendStrict 1)
    endif()

    add_test(NAME api-math-policy-${mode}
      COMMAND gpu-math-policy-test ${GPU_MATH_POLICY_FIXTURE} ${expected}
    )

    set_tests_properties(api-math-policy-${mode} PROPERTIES
      ENVIRONMENT
        "USL_STRICT_IEEE=${strict};USL_RELAXED_FP=${relaxed};USL_FAST_MATH=${fast};USL_METAL_STRICT_IEEE=${metalStrict};USL_BACKEND_STRICT_IEEE=${backendStrict}"
      LABELS "usl;metal;math-policy"
      TIMEOUT 60
    )
  endforeach()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(gpu-metal-frame-pacer-test metal_frame_pacer.m apple_window.m)

  target_link_libraries(gpu-metal-frame-pacer-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-frame-pacer-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-metal-frame-pacer-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-frame-pacer-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-frame-pacer-test QuartzCore "${GPU_FRAMEWORK_QUARTZCORE}")

  foreach(mode classic metal4)
    add_test(NAME metal-frame-pacer-${mode} COMMAND gpu-metal-frame-pacer-test)
    set_tests_properties(metal-frame-pacer-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "frame-pacer" TIMEOUT 20 RUN_SERIAL TRUE)
  endforeach()

endif()

# the pacer on any backend (frame_pacer.c): a window on screen, the main run loop
if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS"
   AND (GPU_BUILD_METAL OR GPU_BUILD_VULKAN OR GPU_BUILD_WEBGPU))
  add_executable(gpu-frame-pacer-test frame_pacer.c frame_pacer_apple.m apple_window.m runner.c)
  target_link_libraries(gpu-frame-pacer-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-frame-pacer-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-frame-pacer-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-frame-pacer-test QuartzCore "${GPU_FRAMEWORK_QUARTZCORE}")
  set(gpu_frame_pacer_env "")
  if(GPU_BUILD_VULKAN AND NOT GPU_BUILD_METAL)
    target_compile_definitions(gpu-frame-pacer-test PRIVATE PACER_TEST_VULKAN=1)
    target_include_directories(gpu-frame-pacer-test PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(gpu-frame-pacer-test PRIVATE Vulkan::Vulkan)
    if(EXISTS "${GPU_VULKAN_ICD}")
      set(gpu_frame_pacer_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD}")
    endif()
  endif()

  add_test(NAME frame-pacer COMMAND gpu-frame-pacer-test)
  set_tests_properties(frame-pacer PROPERTIES
    ENVIRONMENT "${gpu_frame_pacer_env}"
    SKIP_RETURN_CODE 77 LABELS "frame-pacer;onscreen" TIMEOUT 40 RUN_SERIAL TRUE)
  # frames and GPU work where the system doesn't show the view (covered on
  # macOS, the background on iOS), on any Apple backend; static builds also
  # refuse by hand (GPU_TEST_REFUSAL)
  add_executable(gpu-apple-background-test apple_background.m apple_window.m runner.c)
  target_link_libraries(gpu-apple-background-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-apple-background-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-apple-background-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-apple-background-test QuartzCore "${GPU_FRAMEWORK_QUARTZCORE}")
  gpu_enable_c11_atomics(gpu-apple-background-test)
  if(NOT BUILD_SHARED_LIBS AND (GPU_BUILD_VULKAN OR GPU_BUILD_WEBGPU))
    target_compile_definitions(gpu-apple-background-test PRIVATE GPU_TEST_REFUSAL=1)
  endif()

  add_test(NAME apple-background COMMAND gpu-apple-background-test)
  set_tests_properties(apple-background PROPERTIES
    ENVIRONMENT "${gpu_frame_pacer_env}"
    SKIP_RETURN_CODE 77 LABELS "frame-pacer" TIMEOUT 40 RUN_SERIAL TRUE)
elseif(WIN32 AND (GPU_BUILD_DX12 OR GPU_BUILD_VULKAN OR GPU_BUILD_WEBGPU))
  add_executable(gpu-frame-pacer-test frame_pacer.c frame_pacer_win32.c runner.c)
  target_link_libraries(gpu-frame-pacer-test PRIVATE gpu)
  gpu_enable_c11_atomics(gpu-frame-pacer-test)
  add_test(NAME frame-pacer COMMAND gpu-frame-pacer-test)
  set_tests_properties(frame-pacer PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "frame-pacer;onscreen" TIMEOUT 40 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(gpu-metal-renderpass-lifetime-test metal_renderpass_lifetime.m)

  target_include_directories(gpu-metal-renderpass-lifetime-test PRIVATE ${PROJECT_SOURCE_DIR}/src)

  target_link_libraries(gpu-metal-renderpass-lifetime-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-renderpass-lifetime-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-renderpass-lifetime-test Metal "${GPU_FRAMEWORK_METAL}")

  foreach(mode classic metal4)
    add_test(NAME metal-renderpass-lifetime-${mode} COMMAND gpu-metal-renderpass-lifetime-test)
    set_tests_properties(metal-renderpass-lifetime-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "renderpass;memory" TIMEOUT 20 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  add_executable(gpu-metal-submit-options-test metal_submit_options.m)

  target_compile_options(gpu-metal-submit-options-test PRIVATE -Wall -Wextra -Werror)

  target_link_libraries(gpu-metal-submit-options-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-submit-options-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-submit-options-test Metal "${GPU_FRAMEWORK_METAL}")

  foreach(mode classic metal4)
    add_test(NAME metal-submit-options-${mode} COMMAND gpu-metal-submit-options-test)
    set_tests_properties(metal-submit-options-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      LABELS "queue;completion;memory" SKIP_RETURN_CODE 77 TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()

  add_executable(gpu-metal-residency-test metal_residency.m)

  target_link_libraries(gpu-metal-residency-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-residency-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-residency-test Metal "${GPU_FRAMEWORK_METAL}")

  foreach(mode classic metal4)
    add_test(NAME metal-residency-${mode} COMMAND gpu-metal-residency-test)
    set_tests_properties(metal-residency-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "residency;memory" TIMEOUT 20 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  if(NOT BUILD_SHARED_LIBS)
    add_executable(gpu-metal-completion-timing-test metal_completion_timing.m)

    target_compile_definitions(gpu-metal-completion-timing-test PRIVATE
      $<TARGET_PROPERTY:gpu,COMPILE_DEFINITIONS>)
    target_link_libraries(gpu-metal-completion-timing-test PRIVATE gpu)
    target_link_options(gpu-metal-completion-timing-test PRIVATE -Wl,-dead_strip)
    set_target_properties(gpu-metal-completion-timing-test PROPERTIES
      OBJC_STANDARD 11 OBJC_STANDARD_REQUIRED YES OBJC_EXTENSIONS NO)

    add_test(NAME metal-completion-timing COMMAND gpu-metal-completion-timing-test)
    set_tests_properties(metal-completion-timing PROPERTIES LABELS "frame-feedback;timing" TIMEOUT 10)
  endif()

  add_executable(gpu-metal-frame-feedback-test metal_frame_feedback.m apple_window.m)

  target_link_libraries(gpu-metal-frame-feedback-test PRIVATE gpu)
  gpu_link_apple_framework(gpu-metal-frame-feedback-test AppKit "${GPU_FRAMEWORK_UI}")
  gpu_link_apple_framework(gpu-metal-frame-feedback-test Foundation "${GPU_FRAMEWORK_FOUNDATION}")
  gpu_link_apple_framework(gpu-metal-frame-feedback-test Metal "${GPU_FRAMEWORK_METAL}")
  gpu_link_apple_framework(gpu-metal-frame-feedback-test QuartzCore "${GPU_FRAMEWORK_QUARTZCORE}")

  foreach(mode classic metal4)
    add_test(NAME metal-frame-feedback-${mode} COMMAND gpu-metal-frame-feedback-test)
    set_tests_properties(metal-frame-feedback-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "frame-feedback;timing" TIMEOUT 30 RUN_SERIAL TRUE)
  endforeach()
endif()

if((GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS") OR (GPU_BUILD_VULKAN AND NOT EMSCRIPTEN))
  gpu_add_usl_fixtures(GPU_IMAGE_BUFFER_FIXTURES metal api-image-buffer
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_sample.usl")

  add_executable(gpu-image-buffer-test image_buffer.c runner.c ${GPU_IMAGE_BUFFER_FIXTURES})

  set_target_properties(gpu-image-buffer-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  if(NOT MSVC)
    target_compile_options(gpu-image-buffer-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  endif()

  target_link_libraries(gpu-image-buffer-test PRIVATE gpu)

  # every shape and format a buffer stands in for: as the device has them
  # (formats without read-write textures emulated) and all emulated

  gpu_add_usl_fixtures(GPU_IMAGE_BUFFER_FORMAT_FIXTURES metal api-image-buffer-formats
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_formats.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_volume.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_level.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_line.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_render.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_layers.usl"
    "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_layers_render.usl")

  add_executable(gpu-image-buffer-formats-test image_buffer_formats.c runner.c ${GPU_IMAGE_BUFFER_FORMAT_FIXTURES})

  set_target_properties(gpu-image-buffer-formats-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  if(NOT MSVC)
    target_compile_options(gpu-image-buffer-formats-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  endif()

  target_link_libraries(gpu-image-buffer-formats-test PRIVATE gpu)
endif()

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    foreach(path native emulated)
      if(path STREQUAL "emulated")
        set(imageBuffers 1)
      else()
        set(imageBuffers 0)
      endif()

      add_test(NAME image-buffer-${path}-${mode}
        COMMAND gpu-image-buffer-test ${GPU_IMAGE_BUFFER_FIXTURES})
      set_tests_properties(image-buffer-${path}-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_IMAGE_BUFFERS=${imageBuffers};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "storage;image-buffer" TIMEOUT 30 RUN_SERIAL TRUE)
    endforeach()
  endforeach()

  foreach(mode classic metal4)
    foreach(path device emulated)
      if(path STREQUAL "emulated")
        set(imageBuffers 1)
      else()
        set(imageBuffers "")
      endif()

      add_test(NAME image-buffer-formats-${path}-${mode}
        COMMAND gpu-image-buffer-formats-test ${GPU_IMAGE_BUFFER_FORMAT_FIXTURES})
      set_tests_properties(image-buffer-formats-${path}-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_IMAGE_BUFFERS=${imageBuffers};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "storage;image-buffer" TIMEOUT 30 RUN_SERIAL TRUE)
    endforeach()
  endforeach()
endif()

# the same on Vulkan: as the device has them, every read-write image a
# buffer (=1), and every write-only one too, its read-only ones sampled (=2)

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  set(gpu_image_buffer_vulkan_env "")
  if(DEFINED GPU_VULKAN_ICD AND EXISTS "${GPU_VULKAN_ICD}")
    set(gpu_image_buffer_vulkan_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD};")
  endif()

  foreach(path device emulated writes)
    if(path STREQUAL "emulated")
      set(imageBuffers 1)
    elseif(path STREQUAL "writes")
      set(imageBuffers 2)
    else()
      set(imageBuffers "")
    endif()

    add_test(NAME image-buffer-vulkan-${path}
      COMMAND gpu-image-buffer-test ${GPU_IMAGE_BUFFER_FIXTURES})
    add_test(NAME image-buffer-formats-vulkan-${path}
      COMMAND gpu-image-buffer-formats-test ${GPU_IMAGE_BUFFER_FORMAT_FIXTURES})
    set_tests_properties(image-buffer-vulkan-${path} image-buffer-formats-vulkan-${path} PROPERTIES
      ENVIRONMENT "${gpu_image_buffer_vulkan_env}GPU_IMAGE_BUFFERS=${imageBuffers}"
      SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;vulkan" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

# GPU_FEATURE_THREADED_UPLOADS on whichever backend is built: uploaders on
# worker threads and queue writes and submits on the main one, one queue

if(NOT EMSCRIPTEN)
  add_executable(gpu-threaded-uploads-test threaded_uploads.c runner.c)

  set_target_properties(gpu-threaded-uploads-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  if(NOT MSVC)
    target_compile_options(gpu-threaded-uploads-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  endif()

  target_link_libraries(gpu-threaded-uploads-test PRIVATE gpu Threads::Threads)

  if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    foreach(mode classic metal4)
      add_test(NAME threaded-uploads-${mode} COMMAND gpu-threaded-uploads-test)
      set_tests_properties(threaded-uploads-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "upload;threading" TIMEOUT 60 RUN_SERIAL TRUE)
    endforeach()
  else()
    add_test(NAME threaded-uploads COMMAND gpu-threaded-uploads-test)
    set_tests_properties(threaded-uploads PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "upload;threading" TIMEOUT 60 RUN_SERIAL TRUE)
  endif()
endif()

# GPUTrimDevice(GPU_TRIM_ALL) on whichever backend is built: staging and
# command memory given back and made again, a thread trimming meanwhile

if(NOT EMSCRIPTEN)
  add_executable(gpu-trim-test trim.c runner.c)

  set_target_properties(gpu-trim-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  if(NOT MSVC)
    target_compile_options(gpu-trim-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  endif()

  target_link_libraries(gpu-trim-test PRIVATE gpu Threads::Threads)

  if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    foreach(mode classic metal4)
      add_test(NAME trim-device-${mode} COMMAND gpu-trim-test)
      set_tests_properties(trim-device-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "memory;threading" TIMEOUT 60 RUN_SERIAL TRUE)
    endforeach()
  else()
    set(gpu_trim_env "")
    if(GPU_BUILD_VULKAN AND DEFINED GPU_VULKAN_ICD AND EXISTS "${GPU_VULKAN_ICD}")
      set(gpu_trim_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD}")
    endif()
    add_test(NAME trim-device COMMAND gpu-trim-test)
    set_tests_properties(trim-device PROPERTIES
      ENVIRONMENT "${gpu_trim_env}"
      SKIP_RETURN_CODE 77 LABELS "memory;threading" TIMEOUT 60 RUN_SERIAL TRUE)
  endif()
endif()

# barriers order work across command buffers on one queue (any backend)

gpu_add_usl_fixtures(GPU_BARRIER_ORDER_FIXTURES metal api-barrier-order
  "${CMAKE_CURRENT_SOURCE_DIR}/barrier_order_write.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/barrier_order_read.usl")

add_executable(gpu-barrier-order-test barrier_order.c runner.c ${GPU_BARRIER_ORDER_FIXTURES})

set_target_properties(gpu-barrier-order-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(NOT MSVC)
  target_compile_options(gpu-barrier-order-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-barrier-order-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME barrier-order-${mode} COMMAND gpu-barrier-order-test ${GPU_BARRIER_ORDER_FIXTURES} 16)
    set_tests_properties(barrier-order-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode}"
      SKIP_RETURN_CODE 77 LABELS "barrier;ordering" TIMEOUT 120 RUN_SERIAL TRUE)
  endforeach()
else()
  add_test(NAME barrier-order COMMAND gpu-barrier-order-test ${GPU_BARRIER_ORDER_FIXTURES} 16)
  set_tests_properties(barrier-order PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "barrier;ordering" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# write-only storage textures of formats a device may have no storage texture
# of at all: native, and as buffers (GPU_IMAGE_BUFFERS=2 on Metal, WebGPU
# without its texture format tiers)

gpu_add_usl_fixtures(GPU_IMAGE_BUFFER_WRITES_FIXTURES metal api-image-buffer-writes
  "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_writes.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_writes_read.usl")

add_executable(gpu-image-buffer-writes-test image_buffer_writes.c runner.c ${GPU_IMAGE_BUFFER_WRITES_FIXTURES})

set_target_properties(gpu-image-buffer-writes-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-image-buffer-writes-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-image-buffer-writes-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-image-buffer-writes-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    foreach(path native emulated)
      if(path STREQUAL "emulated")
        set(imageBuffers 2)
      else()
        set(imageBuffers "")
      endif()

      add_test(NAME image-buffer-writes-${path}-${mode}
        COMMAND gpu-image-buffer-writes-test metal ${path} ${GPU_IMAGE_BUFFER_WRITES_FIXTURES})
      set_tests_properties(image-buffer-writes-${path}-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_IMAGE_BUFFERS=${imageBuffers};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "storage;image-buffer" TIMEOUT 30 RUN_SERIAL TRUE)
    endforeach()
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  set(gpu_image_buffer_writes_env "")
  if(DEFINED GPU_VULKAN_ICD AND EXISTS "${GPU_VULKAN_ICD}")
    set(gpu_image_buffer_writes_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD};")
  endif()

  add_test(NAME image-buffer-writes-vulkan
    COMMAND gpu-image-buffer-writes-test vulkan any ${GPU_IMAGE_BUFFER_WRITES_FIXTURES})
  add_test(NAME image-buffer-writes-vulkan-emulated
    COMMAND gpu-image-buffer-writes-test vulkan emulated ${GPU_IMAGE_BUFFER_WRITES_FIXTURES})
  set_tests_properties(image-buffer-writes-vulkan PROPERTIES
    ENVIRONMENT "${gpu_image_buffer_writes_env}"
    SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;vulkan" TIMEOUT 60 RUN_SERIAL TRUE)
  set_tests_properties(image-buffer-writes-vulkan-emulated PROPERTIES
    ENVIRONMENT "${gpu_image_buffer_writes_env}GPU_IMAGE_BUFFERS=2"
    SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;vulkan" TIMEOUT 60 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  foreach(tiers device none)
    if(tiers STREQUAL "none")
      set(writesEnv "GPU_WEBGPU_TEXTURE_TIERS=0")
      set(writesPath emulated)
    else()
      set(writesEnv "")
      set(writesPath any)
    endif()

    add_test(NAME image-buffer-writes-webgpu-${tiers}
      COMMAND gpu-image-buffer-writes-test webgpu ${writesPath} ${GPU_IMAGE_BUFFER_WRITES_FIXTURES})
    set_tests_properties(image-buffer-writes-webgpu-${tiers} PROPERTIES
      ENVIRONMENT "${writesEnv}"
      SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;webgpu" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

# unorm and snorm conversions bit for bit against exact rounding, through the
# device's textures and through buffers standing in for them (GPU_IMAGE_BUFFERS=2
# makes buffers of every format's write-only and read-write images)

gpu_add_usl_fixtures(GPU_IMAGE_BUFFER_CONVERSIONS_FIXTURES metal api-image-buffer-conversions
  "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_conversions.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_conversions_read.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/image_buffer_conversions_rw.usl")

add_executable(gpu-image-buffer-conversions-test image_buffer_conversions.c runner.c
  ${GPU_IMAGE_BUFFER_CONVERSIONS_FIXTURES})

set_target_properties(gpu-image-buffer-conversions-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-image-buffer-conversions-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-image-buffer-conversions-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-image-buffer-conversions-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    foreach(path device emulated)
      if(path STREQUAL "emulated")
        set(imageBuffers 2)
      else()
        set(imageBuffers "")
      endif()

      add_test(NAME image-buffer-conversions-${path}-${mode}
        COMMAND gpu-image-buffer-conversions-test metal ${path} ${GPU_IMAGE_BUFFER_CONVERSIONS_FIXTURES})
      set_tests_properties(image-buffer-conversions-${path}-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode};GPU_IMAGE_BUFFERS=${imageBuffers};MTL_DEBUG_LAYER=1"
        SKIP_RETURN_CODE 77 LABELS "storage;image-buffer" TIMEOUT 60 RUN_SERIAL TRUE)
    endforeach()
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  set(gpu_image_buffer_conversions_icd "")
  if(DEFINED GPU_VULKAN_ICD AND EXISTS "${GPU_VULKAN_ICD}")
    set(gpu_image_buffer_conversions_icd "VK_ICD_FILENAMES=${GPU_VULKAN_ICD}")
  endif()

  foreach(path device emulated)
    if(path STREQUAL "emulated")
      set(imageBuffers 2)
    else()
      set(imageBuffers "")
    endif()

    add_test(NAME image-buffer-conversions-vulkan-${path}
      COMMAND gpu-image-buffer-conversions-test vulkan ${path} ${GPU_IMAGE_BUFFER_CONVERSIONS_FIXTURES})
    set_tests_properties(image-buffer-conversions-vulkan-${path} PROPERTIES
      ENVIRONMENT "${gpu_image_buffer_conversions_icd};GPU_IMAGE_BUFFERS=${imageBuffers}"
      SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  foreach(path device emulated)
    if(path STREQUAL "emulated")
      set(conversionsEnv "GPU_IMAGE_BUFFERS=2")
      set(conversionsPath emulated)
    else()
      set(conversionsEnv "")
      set(conversionsPath device)
    endif()

    add_test(NAME image-buffer-conversions-webgpu-${path}
      COMMAND gpu-image-buffer-conversions-test webgpu ${conversionsPath} ${GPU_IMAGE_BUFFER_CONVERSIONS_FIXTURES})
    set_tests_properties(image-buffer-conversions-webgpu-${path} PROPERTIES
      ENVIRONMENT "${conversionsEnv}"
      SKIP_RETURN_CODE 77 LABELS "storage;image-buffer;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
  endforeach()
endif()

# tile kernels on every backend: Metal's tile memory, compute dispatches between
# render segments where tile shading is emulated (src/api/tile.c)

set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader)
gpu_add_usl_fixtures(GPU_TILE_KERNELS_FIXTURE metal api-tile-kernels
  "${CMAKE_CURRENT_SOURCE_DIR}/tile_kernels.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-tile-kernels-test tile_kernels.c runner.c ${GPU_TILE_KERNELS_FIXTURE})

set_target_properties(gpu-tile-kernels-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-tile-kernels-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-tile-kernels-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-tile-kernels-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME tile-kernels-metal-${mode} COMMAND gpu-tile-kernels-test metal ${GPU_TILE_KERNELS_FIXTURE})
    set_tests_properties(tile-kernels-metal-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "tile;imageblock;kernel" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  add_test(NAME tile-kernels-vulkan COMMAND gpu-tile-kernels-test vulkan ${GPU_TILE_KERNELS_FIXTURE})
  set(gpu_tile_kernels_env "")
  if(DEFINED GPU_VULKAN_ICD AND EXISTS "${GPU_VULKAN_ICD}")
    set(gpu_tile_kernels_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD}")
  endif()
  set_tests_properties(tile-kernels-vulkan PROPERTIES
    ENVIRONMENT "${gpu_tile_kernels_env}"
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;kernel;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  add_test(NAME tile-kernels-webgpu COMMAND gpu-tile-kernels-test webgpu ${GPU_TILE_KERNELS_FIXTURE})
  set_tests_properties(tile-kernels-webgpu PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;kernel;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_DX12 AND WIN32)
  add_test(NAME tile-kernels-dx12 COMMAND gpu-tile-kernels-test dx12 ${GPU_TILE_KERNELS_FIXTURE})
  set_tests_properties(tile-kernels-dx12 PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;kernel;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# fragments reading and writing an imageblock on every backend: Metal's tile
# memory, a storage buffer in raster order where imageblocks are emulated
# (src/api/tile.c), dumped by a tile kernel in the same pass

set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader)
gpu_add_usl_fixtures(GPU_TILE_FRAGMENTS_FIXTURE metal api-tile-fragments
  "${CMAKE_CURRENT_SOURCE_DIR}/tile_fragments.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-tile-fragments-test tile_fragments.c runner.c ${GPU_TILE_FRAGMENTS_FIXTURE})

set_target_properties(gpu-tile-fragments-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-tile-fragments-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-tile-fragments-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-tile-fragments-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME tile-fragments-metal-${mode} COMMAND gpu-tile-fragments-test metal ${GPU_TILE_FRAGMENTS_FIXTURE})
    set_tests_properties(tile-fragments-metal-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  add_test(NAME tile-fragments-vulkan COMMAND gpu-tile-fragments-test vulkan ${GPU_TILE_FRAGMENTS_FIXTURE})
  set_tests_properties(tile-fragments-vulkan PROPERTIES
    ENVIRONMENT "${gpu_tile_kernels_env}"
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
  # without fragment shader interlock: the ordinary entries run, the ordered fragments' pipelines are refused
  set(gpu_tile_fragments_unordered_env ${gpu_tile_kernels_env} GPU_RASTER_ORDER=0)
  add_test(NAME tile-fragments-vulkan-unordered COMMAND gpu-tile-fragments-test vulkan ${GPU_TILE_FRAGMENTS_FIXTURE})
  set_tests_properties(tile-fragments-vulkan-unordered PROPERTIES
    ENVIRONMENT "${gpu_tile_fragments_unordered_env}"
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  add_test(NAME tile-fragments-webgpu COMMAND gpu-tile-fragments-test webgpu ${GPU_TILE_FRAGMENTS_FIXTURE})
  set_tests_properties(tile-fragments-webgpu PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_DX12 AND WIN32)
  add_test(NAME tile-fragments-dx12 COMMAND gpu-tile-fragments-test dx12 ${GPU_TILE_FRAGMENTS_FIXTURE})
  set_tests_properties(tile-fragments-dx12 PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
  add_test(NAME tile-fragments-dx12-unordered COMMAND gpu-tile-fragments-test dx12 ${GPU_TILE_FRAGMENTS_FIXTURE})
  set_tests_properties(tile-fragments-dx12-unordered PROPERTIES
    ENVIRONMENT "GPU_RASTER_ORDER=0"
    SKIP_RETURN_CODE 77 LABELS "tile;imageblock;fragment;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# a library whose entries need device features loads where the device lacks
# them: its ordinary entries run, and only the pipelines of the others are
# refused (src/api/library.c, shaderEntriesUnsupported)

set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader,subgroup,subgroup_matrix,shader_f16)
gpu_add_usl_fixtures(GPU_ENTRY_REFUSAL_FIXTURE metal api-entry-refusal
  "${CMAKE_CURRENT_SOURCE_DIR}/entry_refusal.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-entry-refusal-test entry_refusal.c runner.c ${GPU_ENTRY_REFUSAL_FIXTURE})

set_target_properties(gpu-entry-refusal-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-entry-refusal-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-entry-refusal-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-entry-refusal-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME entry-refusal-metal-${mode} COMMAND gpu-entry-refusal-test metal ${GPU_ENTRY_REFUSAL_FIXTURE})
    set_tests_properties(entry-refusal-metal-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "library;metal" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  add_test(NAME entry-refusal-vulkan COMMAND gpu-entry-refusal-test vulkan ${GPU_ENTRY_REFUSAL_FIXTURE})
  set_tests_properties(entry-refusal-vulkan PROPERTIES
    ENVIRONMENT "${gpu_tile_kernels_env}"
    SKIP_RETURN_CODE 77 LABELS "library;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  add_test(NAME entry-refusal-webgpu COMMAND gpu-entry-refusal-test webgpu ${GPU_ENTRY_REFUSAL_FIXTURE})
  set_tests_properties(entry-refusal-webgpu PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_DX12 AND WIN32)
  add_test(NAME entry-refusal-dx12 COMMAND gpu-entry-refusal-test dx12 ${GPU_ENTRY_REFUSAL_FIXTURE})
  set_tests_properties(entry-refusal-dx12 PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# a library past 64 entries: each entry's pipeline, its own static sampler and
# its refusal past the first word of an entry set (src/api/library.c,
# GPUShaderEntrySet); a library past the old table sizes, each pipeline made

set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader)
gpu_add_usl_fixtures(GPU_LIBRARY_ENTRIES_FIXTURE metal api-library-entries
  "${CMAKE_CURRENT_SOURCE_DIR}/library_entries.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

# and one whose tables pass what a fixed table held: 130 kernels of a buffer, a
# texture, a builtin and two static samplers each make 260 resources, 130
# builtins, 260 static samplers and 260 sampled pairs
set(gpu_library_tables_source "")
foreach(i RANGE 129)
  string(APPEND gpu_library_tables_source
    "kern(64, 1, 1) tab_${i}(out: &mut [float] #buffer(0) #group(0), image: texture2d<float> #texture(0) #group(1), "
    "gid: uint #global_id) {\n"
    "  let a = image.sample(sampler(.nearest, .nearest, .nearest, .clampToEdge), float2(0.5), level(0.0))\n"
    "  let b = image.sample(sampler(.linear, .linear, .nearest, .repeat), float2(0.25), level(0.0))\n"
    "  out[gid as usize] = floor(a.x + b.x) + float(gid * 3u + ${i}u)\n"
    "}\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/library_tables.usl" CONTENT "${gpu_library_tables_source}" @ONLY)
gpu_add_usl_fixtures(GPU_LIBRARY_TABLES_FIXTURE metal api-library-entries
  "${CMAKE_CURRENT_BINARY_DIR}/library_tables.usl")

add_executable(gpu-library-entries-test library_entries.c runner.c ${GPU_LIBRARY_ENTRIES_FIXTURE}
  ${GPU_LIBRARY_TABLES_FIXTURE})

set_target_properties(gpu-library-entries-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-library-entries-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-library-entries-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-library-entries-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME library-entries-metal-${mode} COMMAND gpu-library-entries-test metal ${GPU_LIBRARY_ENTRIES_FIXTURE}
      ${GPU_LIBRARY_TABLES_FIXTURE})
    set_tests_properties(library-entries-metal-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "library;metal" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  add_test(NAME library-entries-vulkan COMMAND gpu-library-entries-test vulkan ${GPU_LIBRARY_ENTRIES_FIXTURE}
    ${GPU_LIBRARY_TABLES_FIXTURE})
  set_tests_properties(library-entries-vulkan PROPERTIES
    ENVIRONMENT "${gpu_tile_kernels_env}"
    SKIP_RETURN_CODE 77 LABELS "library;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  add_test(NAME library-entries-webgpu COMMAND gpu-library-entries-test webgpu ${GPU_LIBRARY_ENTRIES_FIXTURE}
    ${GPU_LIBRARY_TABLES_FIXTURE})
  set_tests_properties(library-entries-webgpu PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_DX12 AND WIN32)
  add_test(NAME library-entries-dx12 COMMAND gpu-library-entries-test dx12 ${GPU_LIBRARY_ENTRIES_FIXTURE}
    ${GPU_LIBRARY_TABLES_FIXTURE})
  set_tests_properties(library-entries-dx12 PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# entries that want two layouts at one slot: refused by name
# (src/api/library.c, shaderLayoutsDiffer)

gpu_add_usl_fixtures(GPU_LIBRARY_LAYOUTS_FIXTURE metal api-library-layouts
  "${CMAKE_CURRENT_SOURCE_DIR}/library_layouts.usl")

add_executable(gpu-library-layouts-test library_layouts.c runner.c ${GPU_LIBRARY_LAYOUTS_FIXTURE})

set_target_properties(gpu-library-layouts-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-library-layouts-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-library-layouts-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-library-layouts-test PRIVATE gpu)

foreach(backend METAL VULKAN DX12)
  string(TOLOWER ${backend} name)
  if(GPU_BUILD_${backend} AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS"
     AND (WIN32 OR NOT backend STREQUAL "DX12"))
    add_test(NAME library-layouts-${name} COMMAND gpu-library-layouts-test ${name} ${GPU_LIBRARY_LAYOUTS_FIXTURE})
    set_tests_properties(library-layouts-${name} PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "library;${name}" TIMEOUT 60 RUN_SERIAL TRUE)
  endif()
endforeach()

# 8x8 subgroup matrices on any device that runs kernels: its own, or held in
# the subgroup's registers by USL (src/api/subgroup.c, device.c's
# initSubgroupMatrixDevice); 16x16 ones in 8x8 tiles

set(GPU_USL_FIXTURE_TARGET_CAPS subgroup,subgroup_matrix,shader_f16)
gpu_add_usl_fixtures(GPU_MATRIX8_FIXTURE metal api-matrix8
  "${CMAKE_CURRENT_SOURCE_DIR}/matrix8.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-matrix8-test matrix8.c runner.c ${GPU_MATRIX8_FIXTURE})

set_target_properties(gpu-matrix8-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-matrix8-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-matrix8-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-matrix8-test PRIVATE gpu)

if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  foreach(mode classic metal4)
    add_test(NAME matrix8-metal-${mode} COMMAND gpu-matrix8-test metal ${GPU_MATRIX8_FIXTURE})
    set_tests_properties(matrix8-metal-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "library;subgroup;metal" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  add_test(NAME matrix8-vulkan COMMAND gpu-matrix8-test vulkan ${GPU_MATRIX8_FIXTURE})
  set_tests_properties(matrix8-vulkan PROPERTIES
    ENVIRONMENT "${gpu_tile_kernels_env}"
    SKIP_RETURN_CODE 77 LABELS "library;subgroup;vulkan" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  add_test(NAME matrix8-webgpu COMMAND gpu-matrix8-test webgpu ${GPU_MATRIX8_FIXTURE})
  set_tests_properties(matrix8-webgpu PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;subgroup;webgpu" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

if(GPU_BUILD_DX12 AND WIN32)
  add_test(NAME matrix8-dx12 COMMAND gpu-matrix8-test dx12 ${GPU_MATRIX8_FIXTURE})
  set_tests_properties(matrix8-dx12 PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "library;subgroup;dx12" TIMEOUT 120 RUN_SERIAL TRUE)
endif()

# a tensor kernel's tile and threads, picked for the device and asked of its
# pipeline (src/api/compute.c, GPUGetComputePipelineProperties)

set(GPU_USL_FIXTURE_TARGET_CAPS msl_2_4)
gpu_add_usl_fixtures(GPU_TENSOR_TILES_FIXTURE metal api-tensor-tiles
  "${CMAKE_CURRENT_SOURCE_DIR}/tensor_tiles.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-tensor-tiles-test tensor_tiles.c runner.c ${GPU_TENSOR_TILES_FIXTURE})

set_target_properties(gpu-tensor-tiles-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-tensor-tiles-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-tensor-tiles-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-tensor-tiles-test PRIVATE gpu)

set(gpu_tensor_tiles_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_tensor_tiles_runs metal-classic metal-metal4 metal-loops)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_tensor_tiles_runs vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_tensor_tiles_runs dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_tensor_tiles_runs webgpu)
endif()

foreach(run IN LISTS gpu_tensor_tiles_runs)
  string(REGEX REPLACE "-.*" "" backend "${run}")
  add_test(NAME tensor-tiles-${run} COMMAND gpu-tensor-tiles-test ${backend} ${GPU_TENSOR_TILES_FIXTURE})
  set(env)
  if(run STREQUAL "metal-loops")
    # as on a GPU without matrix units
    list(APPEND env GPU_METAL_TENSOR_UNITS=0 MTL_DEBUG_LAYER=1)
  elseif(run MATCHES "^metal-(.*)")
    list(APPEND env GPU_METAL_MODE=${CMAKE_MATCH_1} MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(tensor-tiles-${run} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "tensor;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()

# a matrix times a vector by the device's operation or in loops, and what a
# device says of that and of reordered rays (include/gpu/device.h)

set(GPU_USL_FIXTURE_TARGET_CAPS msl_2_4)
gpu_add_usl_fixtures(GPU_MATRIX_VECTOR_FIXTURE metal api-matrix-vector
  "${CMAKE_CURRENT_SOURCE_DIR}/matrix_vector.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-matrix-vector-test matrix_vector.c runner.c ${GPU_MATRIX_VECTOR_FIXTURE})

set_target_properties(gpu-matrix-vector-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-matrix-vector-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-matrix-vector-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-matrix-vector-test PRIVATE gpu)

foreach(run IN LISTS gpu_tensor_tiles_runs)
  if(run STREQUAL "metal-loops")
    continue()
  endif()

  string(REGEX REPLACE "-.*" "" backend "${run}")
  add_test(NAME matrix-vector-${run} COMMAND gpu-matrix-vector-test ${backend} ${GPU_MATRIX_VECTOR_FIXTURE})
  set(env)
  if(run MATCHES "^metal-(.*)")
    list(APPEND env GPU_METAL_MODE=${CMAKE_MATCH_1} MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(matrix-vector-${run} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "compute;features;${backend}" TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()

# subgroups everywhere: the device's own, or one lane wide where it has none
# (src/api/device.c; GPU_SUBGROUPS=0 runs the adapter as if it had none). a
# kernel's size, lane and shuffles read back agree with the limits

set(GPU_USL_FIXTURE_TARGET_CAPS subgroup)
gpu_add_usl_fixtures(GPU_SUBGROUP_LANES_FIXTURE metal api-subgroup-lanes
  "${CMAKE_CURRENT_SOURCE_DIR}/subgroup_lanes.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-subgroup-lanes-test subgroup_lanes.c runner.c ${GPU_SUBGROUP_LANES_FIXTURE})

set_target_properties(gpu-subgroup-lanes-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-subgroup-lanes-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-subgroup-lanes-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-subgroup-lanes-test PRIVATE gpu)

set(gpu_subgroup_lanes_backends)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_subgroup_lanes_backends metal)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_subgroup_lanes_backends vulkan)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_subgroup_lanes_backends webgpu)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_subgroup_lanes_backends dx12)
endif()

foreach(backend IN LISTS gpu_subgroup_lanes_backends)
  foreach(mode own one)
    add_test(NAME subgroup-lanes-${backend}-${mode}
      COMMAND gpu-subgroup-lanes-test ${backend} ${GPU_SUBGROUP_LANES_FIXTURE})
    set(env)
    if(mode STREQUAL "one")
      list(APPEND env GPU_SUBGROUPS=0)
    endif()
    if(backend STREQUAL "metal")
      list(APPEND env MTL_DEBUG_LAYER=1)
    elseif(backend STREQUAL "vulkan")
      list(APPEND env ${gpu_tile_kernels_env})
    endif()
    set_tests_properties(subgroup-lanes-${backend}-${mode} PROPERTIES
      ENVIRONMENT "${env}"
      SKIP_RETURN_CODE 77 LABELS "subgroup;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
  endforeach()
endforeach()

# descriptor arrays indexed per invocation: by the device, and by branches
# over the elements where it can't (GPU_DESCRIPTOR_INDEXING=bounded runs
# them so); every element read back, a fragment's mip with its texture or
# cube changing inside a quad

set(GPU_USL_FIXTURE_TARGET_CAPS descriptor_indexing)
gpu_add_usl_fixtures(GPU_BOUNDED_DESCRIPTORS_FIXTURE metal api-bounded-descriptors
  "${CMAKE_CURRENT_SOURCE_DIR}/bounded_descriptors.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-bounded-descriptors-test bounded_descriptors.c runner.c ${GPU_BOUNDED_DESCRIPTORS_FIXTURE})

set_target_properties(gpu-bounded-descriptors-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-bounded-descriptors-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-bounded-descriptors-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-bounded-descriptors-test PRIVATE gpu)

# WebGPU's one way: WGSL picks the elements itself, or by the same branches
# with a sample's level from derivatives before them (its own rule)
set(gpu_bounded_descriptor_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_bounded_descriptor_runs metal:native metal:bounded)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_bounded_descriptor_runs vulkan:native vulkan:bounded)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_bounded_descriptor_runs dx12:native dx12:bounded)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_bounded_descriptor_runs webgpu:wgsl)
endif()

foreach(run IN LISTS gpu_bounded_descriptor_runs)
  string(REPLACE ":" ";" run "${run}")
  list(GET run 0 backend)
  list(GET run 1 mode)
  add_test(NAME bounded-descriptors-${backend}-${mode}
    COMMAND gpu-bounded-descriptors-test ${backend} ${GPU_BOUNDED_DESCRIPTORS_FIXTURE})
  set(env)
  if(mode STREQUAL "bounded")
    list(APPEND env GPU_DESCRIPTOR_INDEXING=bounded)
  endif()
  if(backend STREQUAL "metal")
    list(APPEND env MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(bounded-descriptors-${backend}-${mode} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "descriptor;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()

# an array of samplers whose elements differ, by an integer texture, per
# pixel: each element's state its own word where the device fetches by them

set(GPU_USL_FIXTURE_TARGET_CAPS descriptor_indexing)
gpu_add_usl_fixtures(GPU_INTEGER_SAMPLER_ARRAYS_FIXTURE metal api-integer-sampler-arrays
  "${CMAKE_CURRENT_SOURCE_DIR}/integer_sampler_arrays.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-integer-sampler-arrays-test integer_sampler_arrays.c runner.c ${GPU_INTEGER_SAMPLER_ARRAYS_FIXTURE})

set_target_properties(gpu-integer-sampler-arrays-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-integer-sampler-arrays-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-integer-sampler-arrays-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-integer-sampler-arrays-test PRIVATE gpu)
if(NOT WIN32)
  target_link_libraries(gpu-integer-sampler-arrays-test PRIVATE m)
endif()

set(gpu_integer_sampler_array_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_integer_sampler_array_runs metal:native metal:bounded)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_integer_sampler_array_runs vulkan:native vulkan:bounded)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_integer_sampler_array_runs dx12:native dx12:bounded)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_integer_sampler_array_runs webgpu:wgsl)
endif()

foreach(run IN LISTS gpu_integer_sampler_array_runs)
  string(REPLACE ":" ";" parts "${run}")
  list(GET parts 0 backend)
  list(GET parts 1 mode)
  add_test(NAME integer-sampler-arrays-${backend}-${mode}
    COMMAND gpu-integer-sampler-arrays-test ${backend} ${GPU_INTEGER_SAMPLER_ARRAYS_FIXTURE})
  set(env)
  if(mode STREQUAL "bounded")
    list(APPEND env GPU_DESCRIPTOR_INDEXING=bounded)
  endif()
  if(backend STREQUAL "metal")
    list(APPEND env MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(integer-sampler-arrays-${backend}-${mode} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "texture;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()

# what each device says GPU-C emulates, and the test switches turning it on
add_executable(gpu-emulation-flags-test emulation_flags.c runner.c)

set_target_properties(gpu-emulation-flags-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-emulation-flags-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-emulation-flags-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-emulation-flags-test PRIVATE gpu)

set(gpu_emulation_flag_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_emulation_flag_runs metal:own)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_emulation_flag_runs vulkan:own vulkan:unordered)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_emulation_flag_runs dx12:own dx12:unordered)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_emulation_flag_runs webgpu:own)
endif()

foreach(run IN LISTS gpu_emulation_flag_runs)
  string(REPLACE ":" ";" parts "${run}")
  list(GET parts 0 backend)
  list(GET parts 1 mode)
  add_test(NAME emulation-flags-${backend}-${mode} COMMAND gpu-emulation-flags-test ${backend})
  set(env)
  if(mode STREQUAL "unordered")
    list(APPEND env GPU_RASTER_ORDER=0)
  endif()
  if(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(emulation-flags-${backend}-${mode} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "device;${backend}" TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()

# integer textures by runtime samplers, per pixel: sampled where the device
# can, fetched by the sampler's state the bind group binds where it can't
# (WebGPU, D3D's cubes and pre-6.7 ones)

gpu_add_usl_fixtures(GPU_INTEGER_SAMPLES_FIXTURE metal api-integer-samples
  "${CMAKE_CURRENT_SOURCE_DIR}/integer_samples.usl")

add_executable(gpu-integer-samples-test integer_samples.c runner.c ${GPU_INTEGER_SAMPLES_FIXTURE})

set_target_properties(gpu-integer-samples-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-integer-samples-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-integer-samples-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-integer-samples-test PRIVATE gpu)
if(NOT WIN32)
  target_link_libraries(gpu-integer-samples-test PRIVATE m)
endif()

set(gpu_integer_samples_backends)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_integer_samples_backends metal)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_integer_samples_backends vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_integer_samples_backends dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_integer_samples_backends webgpu)
endif()

foreach(backend IN LISTS gpu_integer_samples_backends)
  add_test(NAME integer-samples-${backend}
    COMMAND gpu-integer-samples-test ${backend} ${GPU_INTEGER_SAMPLES_FIXTURE})
  set(env)
  if(backend STREQUAL "metal")
    list(APPEND env MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(integer-samples-${backend} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "texture;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()

# a kernel that never ends doesn't take its queue's waits with it, once the
# system gives up on the work stalled behind it. Metal does in seconds; on
# MoltenVK nothing ever gives up, and real drivers reset the GPU for it, which
# a suite shouldn't do. With nothing stalled behind it the system may never
# give up, so queue-hang runs it under GPU-C's hang limit: Metal, and Vulkan
# on MoltenVK (a real driver's watchdog may reset the GPU first)

if((GPU_BUILD_METAL OR (GPU_BUILD_VULKAN AND APPLE)) AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  gpu_add_usl_fixtures(GPU_QUEUE_ABORT_FIXTURE metal api-queue-abort
    "${CMAKE_CURRENT_SOURCE_DIR}/queue_abort.usl")

  add_executable(gpu-queue-abort-test queue_abort.c runner.c ${GPU_QUEUE_ABORT_FIXTURE})

  set_target_properties(gpu-queue-abort-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_compile_options(gpu-queue-abort-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(gpu-queue-abort-test PRIVATE gpu)

  if(GPU_BUILD_METAL)
    foreach(mode classic metal4)
      add_test(NAME queue-abort-${mode} COMMAND gpu-queue-abort-test ${GPU_QUEUE_ABORT_FIXTURE})
      set_tests_properties(queue-abort-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode}"
        SKIP_RETURN_CODE 77 LABELS "abort;gpu-timeout" TIMEOUT 120 RUN_SERIAL TRUE)
      add_test(NAME queue-hang-${mode} COMMAND gpu-queue-abort-test ${GPU_QUEUE_ABORT_FIXTURE} hang)
      set_tests_properties(queue-hang-${mode} PROPERTIES
        ENVIRONMENT "GPU_METAL_MODE=${mode}"
        SKIP_RETURN_CODE 77 LABELS "abort;hang-limit" TIMEOUT 60 RUN_SERIAL TRUE)
    endforeach()
  else()
    set(gpu_queue_hang_env "")
    if(EXISTS "${GPU_VULKAN_ICD}")
      set(gpu_queue_hang_env "VK_ICD_FILENAMES=${GPU_VULKAN_ICD}")
    endif()
    add_test(NAME queue-hang COMMAND gpu-queue-abort-test ${GPU_QUEUE_ABORT_FIXTURE} hang)
    set_tests_properties(queue-hang PROPERTIES
      ENVIRONMENT "${gpu_queue_hang_env}"
      SKIP_RETURN_CODE 77 LABELS "abort;hang-limit" TIMEOUT 60 RUN_SERIAL TRUE)
  endif()
endif()

# samplers a group's layout holds, per pixel, drawn and dispatched: native on
# Vulkan, D3D and WebGPU, bound with each group on Metal (classic and Metal 4)

gpu_add_usl_fixtures(GPU_IMMUTABLE_SAMPLERS_FIXTURE metal api-immutable-samplers
  "${CMAKE_CURRENT_SOURCE_DIR}/immutable_samplers.usl")

add_executable(gpu-immutable-samplers-test immutable_samplers.c runner.c ${GPU_IMMUTABLE_SAMPLERS_FIXTURE})

set_target_properties(gpu-immutable-samplers-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-immutable-samplers-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-immutable-samplers-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-immutable-samplers-test PRIVATE gpu)
if(NOT WIN32)
  target_link_libraries(gpu-immutable-samplers-test PRIVATE m)
endif()

set(gpu_immutable_samplers_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_immutable_samplers_runs metal-classic metal-metal4)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_immutable_samplers_runs vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_immutable_samplers_runs dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_immutable_samplers_runs webgpu)
endif()

foreach(run IN LISTS gpu_immutable_samplers_runs)
  string(REGEX REPLACE "-.*" "" backend "${run}")
  add_test(NAME immutable-samplers-${run}
    COMMAND gpu-immutable-samplers-test ${backend} ${GPU_IMMUTABLE_SAMPLERS_FIXTURE})
  set(env)
  if(run MATCHES "^metal-(.*)")
    list(APPEND env GPU_METAL_MODE=${CMAKE_MATCH_1} MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(immutable-samplers-${run} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "sampler;${backend}" TIMEOUT 120 RUN_SERIAL TRUE)
endforeach()

# packed 4x8-bit dots against the CPU's; on Vulkan as OpSDot / OpUDot where
# the device enabled them, and spelled out as on a device without them

gpu_add_usl_fixtures(GPU_PACKED_DOTS_FIXTURE metal api-packed-dots
  "${CMAKE_CURRENT_SOURCE_DIR}/packed_dots.usl")

add_executable(gpu-packed-dots-test packed_dots.c runner.c ${GPU_PACKED_DOTS_FIXTURE})

set_target_properties(gpu-packed-dots-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-packed-dots-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-packed-dots-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-packed-dots-test PRIVATE gpu)

set(gpu_packed_dots_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_packed_dots_runs metal)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_packed_dots_runs vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_packed_dots_runs dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_packed_dots_runs webgpu)
endif()

foreach(backend IN LISTS gpu_packed_dots_runs)
  add_test(NAME packed-dots-${backend} COMMAND gpu-packed-dots-test ${backend} ${GPU_PACKED_DOTS_FIXTURE})
  set(env)
  if(backend STREQUAL "vulkan")
    set(env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(packed-dots-${backend} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "library;${backend}" TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()

# read-only arrays of a fixed size bound as each backend's shader declares them

gpu_add_usl_fixtures(GPU_FIXED_ARRAYS_FIXTURE metal api-fixed-arrays
  "${CMAKE_CURRENT_SOURCE_DIR}/fixed_arrays.usl")

add_executable(gpu-fixed-arrays-test fixed_arrays.c runner.c ${GPU_FIXED_ARRAYS_FIXTURE})

set_target_properties(gpu-fixed-arrays-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-fixed-arrays-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-fixed-arrays-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-fixed-arrays-test PRIVATE gpu)

set(gpu_fixed_arrays_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_fixed_arrays_runs metal)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_fixed_arrays_runs vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_fixed_arrays_runs dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_fixed_arrays_runs webgpu)
endif()

foreach(backend IN LISTS gpu_fixed_arrays_runs)
  add_test(NAME fixed-arrays-${backend} COMMAND gpu-fixed-arrays-test ${backend} ${GPU_FIXED_ARRAYS_FIXTURE})
  set(env)
  if(backend STREQUAL "vulkan")
    set(env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(fixed-arrays-${backend} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "layout;${backend}" TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()

# push constant structs of 1, 2 and 6 bytes in compute, render and tile work

# the kernels are CUDA's, whose devices tests can't count on: their source on
# a device that is here
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  # a library for each type: they have the same buffers of other elements
  set(reduceSource "${PROJECT_SOURCE_DIR}/src/backend/cuda/impl/kernels/reduce.usl")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${reduceSource}")
  file(READ "${reduceSource}" reduceText)
  string(FIND "${reduceText}" "kern(256) " first)
  string(SUBSTRING "${reduceText}" 0 ${first} reduceCommon)
  set(reduceSources)

  foreach(type f32 f16 bf16 i32 u32)
    string(FIND "${reduceText}" "kern(256) reduce_${type}(" first)
    if(first LESS 0)
      message(FATAL_ERROR "reduce.usl has no reduce_${type}")
    endif()
    string(SUBSTRING "${reduceText}" ${first} -1 reduceEntry)
    string(FIND "${reduceEntry}" "\n}\n" last)
    math(EXPR last "${last} + 3")
    string(SUBSTRING "${reduceEntry}" 0 ${last} reduceEntry)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/reduce/reduce_${type}.usl" "${reduceCommon}${reduceEntry}")
    list(APPEND reduceSources "${CMAKE_CURRENT_BINARY_DIR}/reduce/reduce_${type}.usl")
  endforeach()

  gpu_add_usl_fixtures(GPU_COLLECTIVE_REDUCE_FIXTURE metal api-collective-reduce ${reduceSources})
  add_executable(gpu-collective-reduce-test collective_reduce.c runner.c ${GPU_COLLECTIVE_REDUCE_FIXTURE})
  set_target_properties(gpu-collective-reduce-test PROPERTIES
    C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  target_compile_options(gpu-collective-reduce-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(gpu-collective-reduce-test PRIVATE gpu)

  foreach(mode classic metal4)
    add_test(NAME collective-reduce-${mode} COMMAND gpu-collective-reduce-test ${GPU_COLLECTIVE_REDUCE_FIXTURE})
    set_tests_properties(collective-reduce-${mode} PROPERTIES
      ENVIRONMENT "GPU_METAL_MODE=${mode};MTL_DEBUG_LAYER=1"
      SKIP_RETURN_CODE 77 LABELS "collective;metal" TIMEOUT 60 RUN_SERIAL TRUE)
  endforeach()
endif()

set(GPU_USL_FIXTURE_TARGET_CAPS imageblock,tile_shader)
gpu_add_usl_fixtures(GPU_PUSH_SIZES_FIXTURES metal api-push-sizes
  "${CMAKE_CURRENT_SOURCE_DIR}/push_sizes_bool.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/push_sizes_half.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/push_sizes_halves.usl"
  "${CMAKE_CURRENT_SOURCE_DIR}/push_sizes_word.usl")
unset(GPU_USL_FIXTURE_TARGET_CAPS)

add_executable(gpu-push-sizes-test push_sizes.c runner.c ${GPU_PUSH_SIZES_FIXTURES})

set_target_properties(gpu-push-sizes-test PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
  target_compile_definitions(gpu-push-sizes-test PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(gpu-push-sizes-test PRIVATE -UNDEBUG -Wall -Wextra -Werror)
endif()

target_link_libraries(gpu-push-sizes-test PRIVATE gpu)

set(gpu_push_sizes_runs)
if(GPU_BUILD_METAL AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
  list(APPEND gpu_push_sizes_runs metal-classic metal-metal4)
endif()
if(GPU_BUILD_VULKAN AND NOT EMSCRIPTEN)
  list(APPEND gpu_push_sizes_runs vulkan)
endif()
if(GPU_BUILD_DX12 AND WIN32)
  list(APPEND gpu_push_sizes_runs dx12)
endif()
if(GPU_BUILD_WEBGPU AND NOT EMSCRIPTEN)
  list(APPEND gpu_push_sizes_runs webgpu)
endif()

foreach(run IN LISTS gpu_push_sizes_runs)
  string(REGEX REPLACE "-.*" "" backend "${run}")
  add_test(NAME push-sizes-${run} COMMAND gpu-push-sizes-test ${backend} ${GPU_PUSH_SIZES_FIXTURES})
  set(env)
  if(run MATCHES "^metal-(.*)")
    list(APPEND env GPU_METAL_MODE=${CMAKE_MATCH_1} MTL_DEBUG_LAYER=1)
  elseif(backend STREQUAL "vulkan")
    list(APPEND env ${gpu_tile_kernels_env})
  endif()
  set_tests_properties(push-sizes-${run} PROPERTIES
    ENVIRONMENT "${env}"
    SKIP_RETURN_CODE 77 LABELS "layout;${backend}" TIMEOUT 60 RUN_SERIAL TRUE)
endforeach()
