cmake_minimum_required(VERSION 3.20)

project(viewer-da3)

# viewer-da3 — the point cloud of Depth Anything 3's views in a window (-DEVA_ENABLE_WINDOW=ON)
add_executable(${PROJECT_NAME}
    main.cpp
)

add_dependencies(${PROJECT_NAME} experimental-da3-shaders)
