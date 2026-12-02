cmake_minimum_required(VERSION 3.20)

project(demo-lfm2vl)

# demo-lfm2vl — answers one prompt about one image and reports timings
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} experimental-lfm2vl-shaders)
