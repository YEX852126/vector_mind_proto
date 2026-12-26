cmake_minimum_required(VERSION 3.16)
project(vector_mind_proto LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(vector_mind src/main.cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(vector_mind PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

# CUDA build is optional: the CPU target above always builds without nvcc.
# vector_mind_gpu is added only when a CUDA toolkit is found, so a machine
# without CUDA can still run the standard CPU build unchanged.
find_package(CUDAToolkit QUIET)
if(CUDAToolkit_FOUND)
  cmake_minimum_required(VERSION 3.18)
  if(NOT CMAKE_CUDA_COMPILER)
    find_program(CUDA_NVCC_EXECUTABLE nvcc HINTS ${CUDAToolkit_BIN_DIR} /usr/local/cuda/bin)
    if(CUDA_NVCC_EXECUTABLE)
      set(CMAKE_CUDA_COMPILER "${CUDA_NVCC_EXECUTABLE}")
    endif()
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_executable(vector_mind_gpu src/vector_mind_gpu.cu)
  target_include_directories(vector_mind_gpu PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(vector_mind_gpu PRIVATE CUDA::cudart_static)
  set_target_properties(vector_mind_gpu PROPERTIES
    BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
  )
  set_target_properties(vector_mind_gpu PROPERTIES
    CUDA_ARCHITECTURES "86"
  )
  message(STATUS "CUDA toolkit found (${CUDAToolkit_VERSION}); building vector_mind_gpu")
else()
  message(STATUS "CUDA toolkit not found; building CPU target only")
endif()
