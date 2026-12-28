cmake_minimum_required(VERSION 3.16)

project(cppinfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 头文件搜索路径
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

# 可执行文件
file(GLOB_RECURSE CPPINFER_SOURCES CONFIGURE_DEPENDS
    src/*.cpp
)
add_executable(cppinfer ${CPPINFER_SOURCES})

# 打开常用警告
target_compile_options(cppinfer PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)