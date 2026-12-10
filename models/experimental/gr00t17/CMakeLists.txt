cmake_minimum_required(VERSION 3.20)

project(demo-experimental-gr00t17)

# demo-experimental-gr00t17 — GR00T N1.7 on two nets, so a prefill - decode loop re-records nothing
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} production-gr00t17-shaders)
