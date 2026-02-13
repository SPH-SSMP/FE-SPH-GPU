cmake_minimum_required(VERSION 3.11.3)
set(CMAKE_CXX_STANDARD 17)
SET(CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS} "-std=c++11 -pthread")
project(FE-SPH-GPU LANGUAGES CUDA CXX)
enable_language(CUDA)
SET(CUDA_SEPARABLE_COMPILATION ON)
find_package(CUDA QUIET REQUIRED)
set(CUDA_TARGET_ARCH compute_75)
set(CUDA_ARCHITECTURES "75")
file(GLOB project_SRCS src/*.cpp src/Benchmarks/*.cpp src/Benchmarks/*.cu src/*.cu)

#include_directories(/usr/local/cuda/targets/x86_64-linux/include)
#link_directories(/usr/local/cuda/targets/x86_64-linux/lib)

include_directories(/usr/local/cuda-11.0/targets/x86_64-linux/include)
link_directories(/usr/local/cuda-11.0/targets/x86_64-linux/lib)
add_executable(FE-SPH-GPU ${project_SRCS})
set_property(TARGET FE-SPH-GPU PROPERTY CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(FE-SPH-GPU PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
                       --generate-line-info
                       --use_fast_math
                       --relocatable-device-code=true
                       >)
target_link_libraries(FE-SPH-GPU )
set_target_properties(FE-SPH-GPU PROPERTIES CUDA_ARCHITECTURES "75")
