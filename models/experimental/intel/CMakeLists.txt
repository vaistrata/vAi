cmake_minimum_required(VERSION 3.20)

project(bench-intel-gemm)

# bench-intel-gemm — GEMM across vAi (XVE / XMX shaders), oneDNN, oneMKL, OpenVINO and
# SYCL (DPC++). vAi is always built; every other backend joins only when CMake finds it.
# oneMKL and DPC++ need a SYCL compiler: configure with -DCMAKE_CXX_COMPILER=icpx.
add_executable(${PROJECT_NAME}
    main.cpp
    gemm/vAi/gemm.cpp
)

target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The vAi backend drives eva (Vulkan) directly, without the vai engine.
target_link_libraries(${PROJECT_NAME} PRIVATE eva)

################################################################################
# vAi shaders (gemm/vAi/shaders sits deeper than models/CMakeLists.txt's glob)
################################################################################
set(GEMM_VAI_SHADER_OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/gemm/vAi/shaders)
file(GLOB GEMM_VAI_SHADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemm/vAi/shaders/*.comp)
eva_compile_shaders(TARGET ${PROJECT_NAME} OUTPUT_DIR ${GEMM_VAI_SHADER_OUTPUT_DIR} SHADERS ${GEMM_VAI_SHADERS})
target_compile_definitions(${PROJECT_NAME} PRIVATE
    INTEL_GEMM_VAI_SHADER_OUTPUT_DIR="${GEMM_VAI_SHADER_OUTPUT_DIR}")

# Vulkan driver for the vAi backend: a Mesa build's ICD manifest. Defaults to the
# workspace's mesa/build (ANV); empty -> the system driver. VK_DRIVER_FILES set at
# run time still wins.
set(GEMM_MESA_ICD_DEFAULT "${CMAKE_SOURCE_DIR}/../mesa/build/src/intel/vulkan/intel_devenv_icd.x86_64.json")
cmake_path(NORMAL_PATH GEMM_MESA_ICD_DEFAULT)
if(NOT EXISTS "${GEMM_MESA_ICD_DEFAULT}")
    set(GEMM_MESA_ICD_DEFAULT "")
endif()
set(GEMM_VAI_VK_ICD "${GEMM_MESA_ICD_DEFAULT}" CACHE FILEPATH "Vulkan ICD manifest the vAi GEMM backend loads (empty: system)")
if(GEMM_VAI_VK_ICD)
    message(STATUS "[intel-gemm] vAi Vulkan driver: ${GEMM_VAI_VK_ICD}")
    target_compile_definitions(${PROJECT_NAME} PRIVATE INTEL_GEMM_VAI_VK_ICD="${GEMM_VAI_VK_ICD}")
else()
    message(STATUS "[intel-gemm] vAi Vulkan driver: system")
endif()

################################################################################
# Vendor SDKs installed under the workspace's third_party/ (oneAPI, OpenVINO).
# Their package configs go on the search path; a <Pkg>_DIR set by hand still wins.
################################################################################
set(GEMM_THIRD_PARTY_DEFAULT "${CMAKE_SOURCE_DIR}/../third_party")
cmake_path(NORMAL_PATH GEMM_THIRD_PARTY_DEFAULT)
set(GEMM_THIRD_PARTY_DIR "${GEMM_THIRD_PARTY_DEFAULT}" CACHE PATH "Folder holding oneapi/ and openvino-*/")

set(GEMM_ONEAPI_ROOT "${GEMM_THIRD_PARTY_DIR}/oneapi/2026.2" CACHE PATH "oneAPI toolkit root (lib/cmake/{dnnl,mkl,tbb})")
file(GLOB GEMM_OPENVINO_ROOTS LIST_DIRECTORIES true "${GEMM_THIRD_PARTY_DIR}/openvino-*")
list(SORT GEMM_OPENVINO_ROOTS COMPARE NATURAL ORDER DESCENDING)
list(GET GEMM_OPENVINO_ROOTS 0 GEMM_OPENVINO_ROOT_DEFAULT)
set(GEMM_OPENVINO_ROOT "${GEMM_OPENVINO_ROOT_DEFAULT}" CACHE PATH "OpenVINO archive root (runtime/cmake)")

if(EXISTS "${GEMM_ONEAPI_ROOT}/lib/cmake")
    message(STATUS "[intel-gemm] oneAPI: ${GEMM_ONEAPI_ROOT}")
    if(NOT dnnl_DIR)
        set(dnnl_DIR "${GEMM_ONEAPI_ROOT}/lib/cmake/dnnl")
    endif()
    if(NOT MKL_DIR)
        set(MKL_DIR "${GEMM_ONEAPI_ROOT}/lib/cmake/mkl")
    endif()
    # oneDNN needs TBB; OpenVINO takes the same one (oneAPI's 12.x is newer than its bundled copy)
    # so a single libtbb.so.12 is loaded.
    if(NOT TBB_DIR)
        set(TBB_DIR "${GEMM_ONEAPI_ROOT}/lib/cmake/tbb")
    endif()
    # libdnnl.so needs the compiler runtime (libsvml, libimf, libintlc) without a runpath to it.
    # A DT_RPATH (not RUNPATH) also covers indirect dependencies, so the binary runs without
    # setvars.sh / LD_LIBRARY_PATH.
    target_link_directories(${PROJECT_NAME} PRIVATE "${GEMM_ONEAPI_ROOT}/lib")
    set_property(TARGET ${PROJECT_NAME} APPEND PROPERTY BUILD_RPATH "${GEMM_ONEAPI_ROOT}/lib")
    target_link_options(${PROJECT_NAME} PRIVATE "LINKER:--disable-new-dtags")
endif()
if(GEMM_OPENVINO_ROOT AND EXISTS "${GEMM_OPENVINO_ROOT}/runtime/cmake")
    message(STATUS "[intel-gemm] OpenVINO: ${GEMM_OPENVINO_ROOT}")
    if(NOT OpenVINO_DIR)
        set(OpenVINO_DIR "${GEMM_OPENVINO_ROOT}/runtime/cmake")
    endif()
endif()

################################################################################
# oneDNN (GPU runtime: OCL or SYCL)
################################################################################
find_package(dnnl QUIET CONFIG)
if(dnnl_FOUND)
    message(STATUS "[intel-gemm] oneDNN found: ${dnnl_DIR}")
    target_sources(${PROJECT_NAME} PRIVATE gemm/oneDNN/gemm.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE DNNL::dnnl)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GEMM_WITH_ONEDNN)
else()
    message(STATUS "[intel-gemm] oneDNN not found (set dnnl_DIR): skipping")
endif()

################################################################################
# SYCL backends (icpx only): DPC++ always, oneMKL when found.
# -fsycl goes on their sources only; vAi/eva stay plain C++.
################################################################################
set(GEMM_SYCL_SOURCES)
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(STATUS "[intel-gemm] SYCL compiler: DPC++ backend on")
    list(APPEND GEMM_SYCL_SOURCES gemm/DPCPP/gemm.cpp)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GEMM_WITH_DPCPP)

    # oneDNN's GPU runtime is SYCL; with -fsycl its backend times kernels with SYCL events.
    if(dnnl_FOUND)
        list(APPEND GEMM_SYCL_SOURCES gemm/oneDNN/gemm.cpp)
    endif()

    find_package(MKL QUIET CONFIG)
    if(MKL_FOUND AND (TARGET MKL::MKL_SYCL::BLAS OR TARGET MKL::MKL_SYCL))
        message(STATUS "[intel-gemm] oneMKL found: ${MKL_DIR}")
        list(APPEND GEMM_SYCL_SOURCES gemm/oneMKL/gemm.cpp)
        if(TARGET MKL::MKL_SYCL::BLAS)
            target_link_libraries(${PROJECT_NAME} PRIVATE MKL::MKL_SYCL::BLAS)
        else()
            target_link_libraries(${PROJECT_NAME} PRIVATE MKL::MKL_SYCL)
        endif()
        target_compile_definitions(${PROJECT_NAME} PRIVATE GEMM_WITH_ONEMKL)
    else()
        message(STATUS "[intel-gemm] oneMKL not found (set MKL_DIR): skipping")
    endif()
else()
    message(STATUS "[intel-gemm] not a SYCL compiler (icpx): skipping DPC++ and oneMKL")
endif()

if(GEMM_SYCL_SOURCES)
    target_sources(${PROJECT_NAME} PRIVATE ${GEMM_SYCL_SOURCES})
    set_source_files_properties(${GEMM_SYCL_SOURCES} PROPERTIES COMPILE_OPTIONS -fsycl)
    target_link_options(${PROJECT_NAME} PRIVATE -fsycl)
endif()

################################################################################
# OpenCL (hand-written kernel, built at run time by the Intel runtime with IGC).
# The system has the ICD loader but no headers: oneAPI's CL/ headers and loader
# serve when FindOpenCL finds nothing else.
################################################################################
if(EXISTS "${GEMM_ONEAPI_ROOT}/include/CL/cl.h")
    if(NOT OpenCL_INCLUDE_DIR)
        set(OpenCL_INCLUDE_DIR "${GEMM_ONEAPI_ROOT}/include")
    endif()
    if(NOT OpenCL_LIBRARY AND EXISTS "${GEMM_ONEAPI_ROOT}/lib/libOpenCL.so")
        set(OpenCL_LIBRARY "${GEMM_ONEAPI_ROOT}/lib/libOpenCL.so")
    endif()
endif()
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
    message(STATUS "[intel-gemm] OpenCL found: ${OpenCL_LIBRARY}")
    target_sources(${PROJECT_NAME} PRIVATE gemm/openCL/gemm.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE OpenCL::OpenCL)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GEMM_WITH_OPENCL
        INTEL_GEMM_OPENCL_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/gemm/openCL")
else()
    message(STATUS "[intel-gemm] OpenCL not found (set OpenCL_INCLUDE_DIR / OpenCL_LIBRARY): skipping")
endif()

################################################################################
# OpenVINO (GPU plugin)
################################################################################
find_package(OpenVINO QUIET COMPONENTS Runtime)
if(OpenVINO_FOUND)
    message(STATUS "[intel-gemm] OpenVINO found: ${OpenVINO_DIR}")
    target_sources(${PROJECT_NAME} PRIVATE gemm/openVINO/gemm.cpp)
    target_link_libraries(${PROJECT_NAME} PRIVATE openvino::runtime)
    target_compile_definitions(${PROJECT_NAME} PRIVATE GEMM_WITH_OPENVINO)
else()
    message(STATUS "[intel-gemm] OpenVINO not found (set OpenVINO_DIR): skipping")
endif()
