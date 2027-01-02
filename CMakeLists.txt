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

# 库源码（不含入口 main.cpp）
set(CPPINFER_LIB_SOURCES
    src/core/tensor.cpp
    src/core/config.cpp
    src/core/tokenizer.cpp  # 新增
    src/io/safetensors_reader.cpp
)

# 静态库
add_library(cppinfer_lib STATIC ${CPPINFER_LIB_SOURCES})
target_compile_options(cppinfer_lib PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# 可执行文件
add_executable(cppinfer src/main.cpp)
target_link_libraries(cppinfer PRIVATE cppinfer_lib)
target_compile_options(cppinfer PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# 测试
enable_testing()

add_executable(cppinfer_tests
    tests/test_main.cpp
    tests/test_tensor.cpp
    tests/test_config.cpp
    tests/test_safetensors.cpp
    tests/test_log.cpp
)

target_link_libraries(cppinfer_tests PRIVATE cppinfer_lib)
target_compile_options(cppinfer_tests PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

add_test(NAME cppinfer_tests COMMAND cppinfer_tests)