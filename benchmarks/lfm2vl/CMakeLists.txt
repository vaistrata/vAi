cmake_minimum_required(VERSION 3.21)

project(bench-lfm2vl)

# The model owns its definition (net.h) and its checkpoint loader
# (liquid-weights.h, which resolves data/ckpts/lfm2vl/liquid/...), so the bench and
# models/experimental/lfm2vl/demo.cpp can never end up on different weights.
set(MODEL_DIR ${CMAKE_SOURCE_DIR}/models/experimental/lfm2vl)

################################################################################
# vai
################################################################################
add_executable(bench-lfm2vl-vai
    vai/bench.cpp
)

add_dependencies(bench-lfm2vl-vai experimental-lfm2vl-shaders)

target_include_directories(bench-lfm2vl-vai PRIVATE
    ${MODEL_DIR}                           # net.h, liquid-weights.h, processing.h
    ${CMAKE_SOURCE_DIR}/benchmarks/common  # bench-inputs.h, bench-utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/common     # lfm2vl-inputs.h
)

target_link_libraries(bench-lfm2vl-vai PRIVATE
    vAi
)

################################################################################
# llama.cpp
################################################################################
# Optional. benchmarks/scripts/setup-llamacpp.sh installs into the user cache and
# registers it in CMake's package registry, so no path is needed here; an
# explicit -Dllama_DIR or CMAKE_PREFIX_PATH still takes precedence.
# NO_SYSTEM_ENVIRONMENT_PATH: CMake searches prefixes derived from $PATH
# (~/.local/bin -> ~/.local) before the registry, so any other llama.cpp
# installed there would shadow the pinned one.
find_package(llama QUIET CONFIG NO_SYSTEM_ENVIRONMENT_PATH)

# The pinned install carries mtmd, the multimodal library, as a plain library
# beside llama's (it has no CMake package of its own).
if(llama_FOUND)
    find_library(LFM2VL_MTMD_LIBRARY NAMES mtmd HINTS ${LLAMA_LIB_DIR} NO_DEFAULT_PATH)
endif()

if(llama_FOUND AND NOT LLAMA_BUILD_NUMBER EQUAL 11960)
    # The bench calls the pinned release's batch, backend-sampling and mtmd API, which other
    # builds lack or change, and its numbers are recorded against that release.
    message(WARNING "[vAi-bench] llama.cpp build ${LLAMA_BUILD_NUMBER} at ${llama_DIR} != pinned v0.8.0 (b11960): "
                    "skipping bench-lfm2vl-llamacpp. Run benchmarks/scripts/setup-llamacpp.sh, "
                    "or point llama_DIR at a v0.8.0 install.")
elseif(llama_FOUND AND NOT LFM2VL_MTMD_LIBRARY)
    message(WARNING "[vAi-bench] llama.cpp found at ${llama_DIR} without mtmd: skipping bench-lfm2vl-llamacpp. "
                    "Reinstall it with benchmarks/scripts/setup-llamacpp.sh (LLAMA_BUILD_MTMD=ON).")
elseif(llama_FOUND)
    message(STATUS "[vAi-bench] llama.cpp found: ${llama_DIR} (build ${LLAMA_BUILD_NUMBER}), mtmd: ${LFM2VL_MTMD_LIBRARY}")

    # The installed llama.cpp is a Release (/MD) static library; a Debug (/MDd)
    # bench fails to link against it with LNK2038 on MSVC.
    if(CMAKE_CONFIGURATION_TYPES)
        message(STATUS "[vAi-bench] llama.cpp was built Release: build bench-lfm2vl-llamacpp with --config Release")
    endif()

    add_executable(bench-lfm2vl-llamacpp
        llama.cpp/bench.cpp
    )

    target_include_directories(bench-lfm2vl-llamacpp PRIVATE
        ${CMAKE_SOURCE_DIR}/benchmarks/common   # bench-inputs.h, bench-utils.h
        ${CMAKE_CURRENT_SOURCE_DIR}/common      # lfm2vl-inputs.h
    )

    target_link_libraries(bench-lfm2vl-llamacpp PRIVATE
        ${LFM2VL_MTMD_LIBRARY}
        llama
    )
else()
    message(STATUS "[vAi-bench] llama.cpp not found, building bench-lfm2vl-vai only. "
                   "For the llama.cpp counterpart run benchmarks/scripts/setup-llamacpp.sh, "
                   "or point llama_DIR at an existing install.")
endif()
