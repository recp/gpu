/*
 * Copyright (C) 2026 Recep Aslantas
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <stdio.h>
#include <string.h>

/* one more input of the network: tensors hold axis0 last here. */
static MPSGraphTensor*
input(MPSGraph *graph, NSMutableDictionary *feeds, NSArray<NSNumber *> *shape, MPSDataType type, NSString *name) {
  MPSGraphTensor *tensor;

  tensor        = [graph placeholderWithShape:shape dataType:type name:name];
  feeds[tensor] = [[MPSGraphShapedType alloc] initWithShape:shape dataType:type];

  return tensor;
}

/* the identity of an 8 x 16 matrix, or with types a * b + c + d for matrices a
 * and b in half, 32-bit integers c of rank 3 and one row d of 8-bit integers.
 */
static int
make_model(NSString *path, BOOL types) {
  MPSGraph                                  *graph;
  MPSGraphTensor                            *a;
  MPSGraphTensor                            *b;
  MPSGraphTensor                            *c;
  MPSGraphTensor                            *d;
  MPSGraphTensor                            *output;
  NSMutableDictionary                       *feeds;
  MPSGraphExecutable                        *executable;
  MPSGraphExecutableSerializationDescriptor *serialization;
  NSURL                                     *url;

  graph = [MPSGraph new];
  feeds = [NSMutableDictionary new];

  if (types) {
    a      = input(graph, feeds, @[@8, @16], MPSDataTypeFloat16, @"inputA");
    b      = input(graph, feeds, @[@16, @8], MPSDataTypeFloat16, @"inputB");
    c      = input(graph, feeds, @[@2, @8, @8], MPSDataTypeInt32, @"inputC");
    d      = input(graph, feeds, @[@8], MPSDataTypeInt8, @"inputD");
    output = [graph matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    output = [graph additionWithPrimaryTensor:output
                              secondaryTensor:[graph castTensor:c toType:MPSDataTypeFloat16 name:nil]
                                         name:nil];
    output = [graph additionWithPrimaryTensor:output
                              secondaryTensor:[graph castTensor:d toType:MPSDataTypeFloat16 name:nil]
                                         name:@"output"];
  } else {
    a      = input(graph, feeds, @[@8, @16], MPSDataTypeFloat32, @"inputA");
    output = [graph identityWithTensor:a name:@"output"];
  }

  executable = [graph compileWithDevice:nil
                                 feeds:feeds
                         targetTensors:@[output]
                      targetOperations:nil
                 compilationDescriptor:nil];

  if (!executable)
    return 0;

  serialization                         = [MPSGraphExecutableSerializationDescriptor new];
  serialization.minimumDeploymentTarget = @"26.0";

  url = [NSURL fileURLWithPath:[path stringByAppendingPathComponent:@"library.mpsgraphpackage"]];
  [executable serializeToMPSGraphPackageAtURL:url descriptor:serialization];
  return [[NSFileManager defaultManager] fileExistsAtPath:url.path];
}

static int
check_pipeline(NSString *path) {
  NSInteger                              dimensions[MTL_TENSOR_MAX_RANK];
  id<MTLDevice>                          device;
  id<MTLLibrary>                         library;
  id<MTL4Compiler>                       compiler;
  id<MTL4MachineLearningPipelineState>   pipeline;
  MTL4CompilerDescriptor                *compilerInfo;
  MTL4LibraryFunctionDescriptor         *function;
  MTL4MachineLearningPipelineDescriptor *descriptor;
  MTL4PipelineOptions                   *options;
  MTLFunctionReflection                 *reflection;
  id<MTLBinding>                         binding;
  id<MTLTensorBinding>                   tensor;
  MTLTensorExtents                      *extents;
  NSError                               *error = nil;
  NSUInteger                             i;

  device  = MTLCreateSystemDefaultDevice();
  library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];

  if (!library) {
    fprintf(stderr, "library failed: %s\n", error.localizedDescription.UTF8String);
    return 0;
  }

  compilerInfo = [MTL4CompilerDescriptor new];
  compiler     = [device newCompilerWithDescriptor:compilerInfo error:&error];

  function         = [MTL4LibraryFunctionDescriptor new];
  function.library = library;
  function.name    = @"main";

  options                  = [MTL4PipelineOptions new];
  options.shaderReflection = MTL4ShaderReflectionBindingInfo;

  descriptor                                   = [MTL4MachineLearningPipelineDescriptor new];
  descriptor.machineLearningFunctionDescriptor = function;
  descriptor.options                           = options;

  reflection = [library reflectionForFunctionWithName:@"main"];

  if (!compiler || !reflection)
    return 0;

  for (binding in reflection.bindings) {
    tensor = (id<MTLTensorBinding>)binding;
    printf("binding name=%s slot=%lu access=%lu rank=%lu\n", binding.name.UTF8String,
           (unsigned long)binding.index, (unsigned long)binding.access,
           (unsigned long)tensor.dimensions.rank);

    if (binding.access == MTLBindingAccessWriteOnly)
      continue;

    for (i = 0; i < tensor.dimensions.rank; i++)
      dimensions[i] = [tensor.dimensions extentAtDimensionIndex:i];

    extents = [[MTLTensorExtents alloc] initWithRank:tensor.dimensions.rank values:dimensions];
    [descriptor setInputDimensions:extents atBufferIndex:binding.index];
  }

  pipeline = [compiler newMachineLearningPipelineStateWithDescriptor:descriptor error:&error];

  if (!pipeline) {
    fprintf(stderr, "pipeline failed: %s\n", error.localizedDescription.UTF8String);
    return 0;
  }

  printf("native scratch=%lu\n", (unsigned long)pipeline.intermediatesHeapSize);
  return 1;
}

int
main(int argc, const char *argv[]) {
  NSString *path;
  NSString *manifest;
  NSError  *error = nil;

  if (argc != 2 && (argc != 3 || strcmp(argv[2], "types") != 0))
    return 2;

  @autoreleasepool {
    path = [NSString stringWithUTF8String:argv[1]];

    if (![[NSFileManager defaultManager] createDirectoryAtPath:path
                                 withIntermediateDirectories:YES
                                                  attributes:nil
                                                       error:&error] || !make_model(path, argc == 3))
      return 1;

    manifest = @"{\"mtlpackage\":{\"version\":{\"major\":1,\"minor\":0,\"patch\":0},"
                "\"pkgtype\":\"MLLibrary\",\"content\":{\"mpspkgname\":\"library.mpsgraphpackage\"}}}";

    if (![manifest writeToFile:[path stringByAppendingPathComponent:@"manifest.json"]
                   atomically:YES
                     encoding:NSUTF8StringEncoding
                        error:&error])
      return 1;

    return check_pipeline(path) ? 0 : 1;
  }
}
