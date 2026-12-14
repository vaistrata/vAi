cmake_minimum_required(VERSION 3.21)

project(bench-gr00t17)

# The model owns its definition (net.h, the two-net version the demos time) and its
# checkpoint loader (nvidia-weights.h, which resolves data/ckpts/gr00t17/nvidia/...);
# the benches take only its prompt, frame and noise helpers (production's processing.h),
# so every framework gets the same input.
set(MODEL_DIR ${CMAKE_SOURCE_DIR}/models/experimental/gr00t17)

################################################################################
# common: what the comparison runtimes below share
################################################################################
# The comparison benches share only the CPU input preparation with vAi: its image
# processor and tokenizer, compiled in without linking vAi itself.
function(bench_gr00t17_configure_target target_name)
    target_sources(${target_name} PRIVATE
        ${CMAKE_SOURCE_DIR}/vai/utils/image-processor.cpp
        ${CMAKE_SOURCE_DIR}/vai/utils/tokenizer.cpp)
    target_include_directories(${target_name} PRIVATE
        ${CMAKE_SOURCE_DIR}                    # vai/utils/*.h, models/production/gr00t17/processing.h
        ${CMAKE_SOURCE_DIR}/benchmarks/common) # bench-inputs.h, bench-utils.h
    target_compile_features(${target_name} PRIVATE cxx_std_20)
endfunction()

################################################################################
# vai
################################################################################
add_executable(bench-gr00t17-vai
    vai/bench.cpp
)

target_include_directories(bench-gr00t17-vai PRIVATE
    ${MODEL_DIR}                           # net.h, nvidia-weights.h
    ${CMAKE_SOURCE_DIR}/benchmarks/common  # bench-inputs.h, bench-utils.h
)

target_link_libraries(bench-gr00t17-vai PRIVATE
    vAi
)

# The vision tower's position embedding is a kernel of the model's own.
add_dependencies(bench-gr00t17-vai production-gr00t17-shaders)

################################################################################
# OpenVINO
################################################################################
# Optional. Found by OpenVINO_DIR: the cmake/ folder of an OpenVINO install, or of the
# openvino pip package (<site-packages>/openvino/cmake), which ships the C++ runtime too.
# The bench runs the bundle scripts/export-openvino.py writes; see README.md.
find_package(OpenVINO QUIET COMPONENTS Runtime)

if(OpenVINO_FOUND AND (OpenVINO_VERSION VERSION_LESS 2026.5 OR OpenVINO_VERSION VERSION_GREATER_EQUAL 2026.6))
    # The bench's numbers are recorded against this release, and the export checks it too.
    message(WARNING "[vAi-bench] OpenVINO ${OpenVINO_VERSION} at ${OpenVINO_DIR} != pinned 2026.5: "
                    "skipping bench-gr00t17-openvino. Point OpenVINO_DIR at a 2026.5 install.")
elseif(OpenVINO_FOUND)
    message(STATUS "[vAi-bench] OpenVINO found: ${OpenVINO_DIR} (${OpenVINO_VERSION})")

    add_executable(bench-gr00t17-openvino
        openvino/bench.cpp
    )
    bench_gr00t17_configure_target(bench-gr00t17-openvino)
    target_link_libraries(bench-gr00t17-openvino PRIVATE
        openvino::runtime
    )

    # OpenVINO loads its device plugins from the folder of its own library, so the bench
    # runs with that folder on the library path rather than with copies next to it.
    get_target_property(_openvinoLibrary openvino::runtime IMPORTED_LOCATION_RELEASE)
    if(_openvinoLibrary)
        get_filename_component(_openvinoLibDir "${_openvinoLibrary}" DIRECTORY)
        if(WIN32)   # an imported DLL's location is the DLL, not its import library
            message(STATUS "[vAi-bench] bench-gr00t17-openvino runs with ${_openvinoLibDir} on PATH")
        else()
            message(STATUS "[vAi-bench] bench-gr00t17-openvino runs with ${_openvinoLibDir} on LD_LIBRARY_PATH")
        endif()
    endif()
else()
    message(STATUS "[vAi-bench] OpenVINO not found, skipping bench-gr00t17-openvino. "
                   "Point OpenVINO_DIR at an OpenVINO 2026.5 install's cmake/ folder (see benchmarks/gr00t17/README.md).")
endif()
