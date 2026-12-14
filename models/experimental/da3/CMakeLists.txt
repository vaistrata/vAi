cmake_minimum_required(VERSION 3.20)

project(demo-da3)

# demo-da3 — estimates depth for one or more views and reports timings
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} experimental-da3-shaders)
