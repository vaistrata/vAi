cmake_minimum_required(VERSION 3.21)

project(bench-gr00t17)

set(MODEL_DIR ${CMAKE_SOURCE_DIR}/models/experimental/gr00t17)

add_executable(bench-gr00t17-vai
    vai/bench.cpp
)
target_include_directories(bench-gr00t17-vai PRIVATE
    ${MODEL_DIR}
    ${CMAKE_SOURCE_DIR}/benchmarks/common
)
target_link_libraries(bench-gr00t17-vai PRIVATE
    vAi
)
add_dependencies(bench-gr00t17-vai production-gr00t17-shaders)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
endif()

function(bench_gr00t17_configure_target target_name)
    target_sources(${target_name} PRIVATE ${CMAKE_SOURCE_DIR}/vai/utils/image-processor.cpp)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/benchmarks/common)
endfunction()

if(DEFINED ENV{XDG_CACHE_HOME} AND NOT "$ENV{XDG_CACHE_HOME}" STREQUAL "")
    set(_benchCache "$ENV{XDG_CACHE_HOME}/vai")
else()
    set(_benchCache "$ENV{HOME}/.cache/vai")
endif()

################################################################################
# TensorRT Edge-LLM (GR00T N1.7 runtime)
################################################################################
if(NOT DEFINED TensorRTEdgeLLM_ROOT)
    set(TensorRTEdgeLLM_ROOT "$ENV{TensorRTEdgeLLM_ROOT}")
    if(NOT TensorRTEdgeLLM_ROOT)
        set(TensorRTEdgeLLM_ROOT "${_benchCache}/TensorRT-Edge-LLM")
    endif()
endif()

find_package(CUDAToolkit QUIET)

set(_edgellmVersion "")
set(_edgellmVersionHeader "${TensorRTEdgeLLM_ROOT}/include/tensorrt_edgellm/common/version.h")
if(EXISTS "${_edgellmVersionHeader}" AND EXISTS "${TensorRTEdgeLLM_ROOT}/.cuda-arch")
    set(_edgellmVersion "of unknown release")
    file(STRINGS "${_edgellmVersionHeader}" _edgellmLine REGEX "kRUNTIME_VERSION = \"[^\"]+\"" LIMIT_COUNT 1)
    if(_edgellmLine)
        string(REGEX REPLACE ".*kRUNTIME_VERSION = \"([^\"]+)\".*" "\\1" _edgellmVersion "${_edgellmLine}")
    endif()
    unset(_edgellmLine)
endif()
unset(_edgellmVersionHeader)

find_path(TensorRT_INCLUDE_DIR NvInfer.h HINTS "${TENSORRT_ROOT}" ENV TENSORRT_ROOT PATH_SUFFIXES include)
find_library(TensorRT_LIBRARY nvinfer HINTS "${TENSORRT_ROOT}" ENV TENSORRT_ROOT PATH_SUFFIXES lib lib64)
mark_as_advanced(TensorRT_INCLUDE_DIR TensorRT_LIBRARY)

if(_edgellmVersion AND NOT _edgellmVersion STREQUAL "0.12.1")
    message(WARNING "[vAi-bench] TensorRT Edge-LLM ${_edgellmVersion} at ${TensorRTEdgeLLM_ROOT} != pinned 0.12.1: "
                    "skipping bench-gr00t17-trt. Run benchmarks/scripts/setup-trt-edge-llm.sh, "
                    "or point TensorRTEdgeLLM_ROOT at the v0.12.1 install it makes.")
elseif(_edgellmVersion AND NOT EXISTS "${TensorRTEdgeLLM_ROOT}/.vai.patch")
    message(WARNING "[vAi-bench] Edge-LLM lacks GPU timing support. Run benchmarks/scripts/setup-trt-edge-llm.sh "
                    "and reconfigure to build bench-gr00t17-trt.")
elseif(_edgellmVersion AND NOT (CUDAToolkit_FOUND AND TensorRT_INCLUDE_DIR AND TensorRT_LIBRARY))
    message(STATUS "[vAi-bench] TensorRT Edge-LLM found at ${TensorRTEdgeLLM_ROOT}, but not the CUDA toolkit "
                   "or the TensorRT SDK it was built with: skipping bench-gr00t17-trt. "
                   "Point CUDAToolkit_ROOT and TENSORRT_ROOT at them.")
elseif(_edgellmVersion)
    message(STATUS "[vAi-bench] TensorRT Edge-LLM found: ${TensorRTEdgeLLM_ROOT} (${_edgellmVersion})")

    # edgellmCore holds relocatable device code, which a C++ link leaves unresolved: an
    # empty CUDA source gives the bench a device link, for the SM the setup built for.
    if(NOT CMAKE_CUDA_COMPILER)
        set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
    endif()
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif()
    enable_language(CUDA)
    file(STRINGS "${TensorRTEdgeLLM_ROOT}/.cuda-arch" _edgellmArch LIMIT_COUNT 1)
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/edgellm-device-link.cu" CONTENT "")

    find_package(Threads REQUIRED)
    add_executable(bench-gr00t17-trt
        trt/bench.cpp
        ${CMAKE_CURRENT_BINARY_DIR}/edgellm-device-link.cu
    )
    bench_gr00t17_configure_target(bench-gr00t17-trt)
    set_target_properties(bench-gr00t17-trt PROPERTIES
        CUDA_ARCHITECTURES "${_edgellmArch}"
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_RUNTIME_LIBRARY Shared
        CUDA_STANDARD 17)
    target_include_directories(bench-gr00t17-trt PRIVATE
        ${TensorRTEdgeLLM_ROOT}/include
        ${TensorRTEdgeLLM_ROOT}/include/tensorrt_edgellm
        ${TensorRT_INCLUDE_DIR})
    target_compile_definitions(bench-gr00t17-trt PRIVATE
        STB_IMAGE_STATIC
        VAI_EDGELLM_PLUGIN_PATH="${TensorRTEdgeLLM_ROOT}/lib/libNvInfer_edgellm_plugin.so"
    )
    target_link_libraries(bench-gr00t17-trt PRIVATE
        ${TensorRTEdgeLLM_ROOT}/lib/libgr00tExperimental.a
        ${TensorRTEdgeLLM_ROOT}/lib/libedgellmCore.a
        ${TensorRTEdgeLLM_ROOT}/lib/libedgellmChatTemplate.a
        ${TensorRTEdgeLLM_ROOT}/lib/libxgrammarCore.a
        ${TensorRT_LIBRARY}
        CUDA::cudart
        ${CMAKE_DL_LIBS}
        Threads::Threads
    )
    file(GLOB _edgellmCuteDsl "${TensorRTEdgeLLM_ROOT}/lib/libcutedsl_*.a")
    if(_edgellmCuteDsl)
        target_link_libraries(bench-gr00t17-trt PRIVATE ${_edgellmCuteDsl} CUDA::cuda_driver)
    endif()
    unset(_edgellmCuteDsl)
    unset(_edgellmArch)
else()
    message(STATUS "[vAi-bench] TensorRT Edge-LLM not found, skipping bench-gr00t17-trt. "
                   "For it run benchmarks/scripts/setup-trt-edge-llm.sh, or point TensorRTEdgeLLM_ROOT at the install it makes.")
endif()
unset(_edgellmVersion)

################################################################################
# MIGraphX
################################################################################
if(NOT DEFINED migraphx_DIR AND NOT DEFINED ENV{migraphx_DIR}
   AND EXISTS "${_benchCache}/migraphx/lib/cmake/migraphx/migraphx-config.cmake")
    set(migraphx_DIR "${_benchCache}/migraphx/lib/cmake/migraphx")
endif()

if(DEFINED ENV{ROCM_PATH})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}")
elseif(EXISTS "/opt/rocm")
    list(APPEND CMAKE_PREFIX_PATH "/opt/rocm")
endif()

set(MIGRAPHX_GPU_HIP_FLAGS "-Wno-gcc-install-dir-libstdcxx" CACHE STRING
    "Default native MIGraphX HIP compiler flags")

find_package(migraphx 2.18...<2.19 QUIET CONFIG)
if(NOT migraphx_FOUND)
    find_package(migraphx QUIET CONFIG)
endif()
find_package(hip QUIET CONFIG)

set(MIGRAPHX_GEMM_PROVIDER "mlir" CACHE STRING "GEMM backend of the MIGraphX bench: mlir or hipblaslt")
set_property(CACHE MIGRAPHX_GEMM_PROVIDER PROPERTY STRINGS mlir hipblaslt)
if(NOT MIGRAPHX_GEMM_PROVIDER MATCHES "^(hipblaslt|mlir)$")
    message(FATAL_ERROR "[vAi-bench] MIGRAPHX_GEMM_PROVIDER must be mlir or hipblaslt, not '${MIGRAPHX_GEMM_PROVIDER}'")
endif()

if(NOT TARGET migraphx::c OR NOT (TARGET hip::amdhip64 OR TARGET hip::host))
    message(STATUS "[vAi-bench] MIGraphX or HIP not found on Linux, skipping bench-gr00t17-migraphx. "
                   "For it run benchmarks/scripts/setup-migraphx.sh, or point migraphx_DIR at an existing install.")
    return()
endif()

set(_migraphxVersion "${migraphx_VERSION_MAJOR}.${migraphx_VERSION_MINOR}")
if(_migraphxVersion STREQUAL ".")
    get_target_property(_migraphxIncludes migraphx::c INTERFACE_INCLUDE_DIRECTORIES)
    find_file(_migraphxVersionHeader migraphx/version.h HINTS ${_migraphxIncludes} NO_DEFAULT_PATH NO_CACHE)
    set(_migraphxVersion "of unknown release")
    if(_migraphxVersionHeader)
        file(STRINGS "${_migraphxVersionHeader}" _migraphxLines REGEX "MIGRAPHX_VERSION_(MAJOR|MINOR) ")
        string(REGEX REPLACE ".*MIGRAPHX_VERSION_MAJOR ([0-9]+).*" "\\1" _major "${_migraphxLines}")
        string(REGEX REPLACE ".*MIGRAPHX_VERSION_MINOR ([0-9]+).*" "\\1" _minor "${_migraphxLines}")
        set(_migraphxVersion "${_major}.${_minor}")
    endif()
endif()
if(NOT _migraphxVersion STREQUAL "2.18")
    message(WARNING "[vAi-bench] MIGraphX ${_migraphxVersion} at ${migraphx_DIR} != pinned 2.18 (rocm-10.1): "
                    "skipping bench-gr00t17-migraphx. Run benchmarks/scripts/setup-migraphx.sh, "
                    "or point migraphx_DIR at an install of 2.18.")
    return()
endif()

message(STATUS "[vAi-bench] MIGraphX found: ${migraphx_DIR} (${_migraphxVersion}), GEMM through ${MIGRAPHX_GEMM_PROVIDER}")

add_executable(bench-gr00t17-migraphx
    migraphx/bench.cpp
)
bench_gr00t17_configure_target(bench-gr00t17-migraphx)
target_link_libraries(bench-gr00t17-migraphx PRIVATE migraphx::c)
get_filename_component(_migraphxLibDir "${migraphx_DIR}/../.." ABSOLUTE)
if(EXISTS "${_migraphxLibDir}/libamdhip64.so.7" AND TARGET hip::amdhip64)
    # Keep the system HIP headers after MIGraphX. ROCm also ships its own MIGraphX headers.
    add_library(bench-gr00t17-hip-headers INTERFACE)
    get_target_property(_hipIncludes hip::amdhip64 INTERFACE_INCLUDE_DIRECTORIES)
    get_target_property(_hipDefinitions hip::amdhip64 INTERFACE_COMPILE_DEFINITIONS)
    if(_hipIncludes)
        target_include_directories(bench-gr00t17-hip-headers SYSTEM INTERFACE ${_hipIncludes})
    endif()
    if(_hipDefinitions)
        target_compile_definitions(bench-gr00t17-hip-headers INTERFACE ${_hipDefinitions})
    endif()
    target_link_libraries(bench-gr00t17-migraphx PRIVATE
        bench-gr00t17-hip-headers "${_migraphxLibDir}/libamdhip64.so.7")
    message(STATUS "[vAi-bench] bench-gr00t17-migraphx runs on the ROCm runtime in ${_migraphxLibDir}")
elseif(TARGET hip::amdhip64)
    target_link_libraries(bench-gr00t17-migraphx PRIVATE hip::amdhip64)
else()
    target_link_libraries(bench-gr00t17-migraphx PRIVATE hip::host)
endif()
target_compile_definitions(bench-gr00t17-migraphx PRIVATE
    __HIP_PLATFORM_AMD__=1
    MIGRAPHX_GPU_HIP_FLAGS_DEFAULT="${MIGRAPHX_GPU_HIP_FLAGS}"
    MIGRAPHX_GEMM_PROVIDER_DEFAULT="${MIGRAPHX_GEMM_PROVIDER}"
)
