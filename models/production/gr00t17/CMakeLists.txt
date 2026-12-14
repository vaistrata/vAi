cmake_minimum_required(VERSION 3.20)

project(demo-gr00t17)

# demo-gr00t17 — turns three camera views at two moments, a task and the robot's state into one action chunk
add_executable(${PROJECT_NAME}
    demo.cpp
)

add_dependencies(${PROJECT_NAME} production-gr00t17-shaders)
