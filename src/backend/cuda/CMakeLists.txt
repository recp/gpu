target_compile_definitions(gpu PRIVATE GPU_ENABLE_CUDA=1)
target_sources(gpu PRIVATE
  init.c
  impl/buffer.c
  impl/cmdque.c
  impl/binding.c
  impl/collective.c
  impl/compute.c
  impl/device.c
  impl/driver.c
  impl/format.c
  impl/group.c
  impl/held.c
  impl/indirect.c
  impl/instance.c
  impl/library.c
  impl/module.c
  impl/multigpu.c
  impl/peer_link.c
  impl/pool.c
  impl/sampler.c
  impl/sampler_plan.c
  impl/tensor_map.c
  impl/texture.c
  impl/texture_plan.c
  impl/timeline.c
  impl/transfer.c
  impl/upload.c
  impl/world.c
)

if(CMAKE_DL_LIBS)
  target_link_libraries(gpu PRIVATE ${CMAKE_DL_LIBS})
endif()
