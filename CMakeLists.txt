
cmake_minimum_required(VERSION 3.16)

project(cppinfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(ExternalProject)

# ============================================================
# ICU 配置
# ============================================================

set(ICU_VERSION 78.3)

# ICU 源码目录
set(ICU_SOURCE_DIR
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/icu/source/source
)

# ICU 编译安装目录
set(ICU_INSTALL_DIR
    ${CMAKE_BINARY_DIR}/_deps/icu-install
)

# ICU 构建工作目录
set(ICU_BINARY_DIR
    ${CMAKE_BINARY_DIR}/_deps/icu-build
)

if(APPLE)
    set(ICU_PLATFORM macOS)
elseif(UNIX)
    set(ICU_PLATFORM Linux)
else()
    message(FATAL_ERROR
        "ICU auto-build currently supports macOS and Linux only"
    )
endif()

# ============================================================
# 下载、编译和安装 ICU
# ============================================================

ExternalProject_Add(icu_external

    URL
        https://github.com/unicode-org/icu/releases/download/release-${ICU_VERSION}/icu4c-${ICU_VERSION}-sources.tgz

    # 固定下载包的 SHA256，防止下载内容意外变化
    URL_HASH
        SHA256=3a2e7a47604ba702f345878308e6fefeca612ee895cf4a5f222e7955fabfe0c0

    DOWNLOAD_EXTRACT_TIMESTAMP TRUE

    SOURCE_DIR
        ${ICU_SOURCE_DIR}

    BINARY_DIR
        ${ICU_BINARY_DIR}

    CONFIGURE_COMMAND
        <SOURCE_DIR>/source/runConfigureICU
        macOS
        --prefix=${ICU_INSTALL_DIR}
        --enable-static
        --disable-shared

    BUILD_COMMAND
        make -j4

    INSTALL_COMMAND
        make install

    BUILD_BYPRODUCTS
        ${ICU_INSTALL_DIR}/lib/libicui18n.a
        ${ICU_INSTALL_DIR}/lib/libicuuc.a
        ${ICU_INSTALL_DIR}/lib/libicudata.a
)

# ============================================================
# ICU 静态库导入目标
# ============================================================

add_library(ICU::data STATIC IMPORTED GLOBAL)
add_library(ICU::uc STATIC IMPORTED GLOBAL)
add_library(ICU::i18n STATIC IMPORTED GLOBAL)

set_target_properties(ICU::data PROPERTIES
    IMPORTED_LOCATION
        ${ICU_INSTALL_DIR}/lib/libicudata.a
)

set_target_properties(ICU::uc PROPERTIES
    IMPORTED_LOCATION
        ${ICU_INSTALL_DIR}/lib/libicuuc.a
)

set_target_properties(ICU::i18n PROPERTIES
    IMPORTED_LOCATION
        ${ICU_INSTALL_DIR}/lib/libicui18n.a
)

# ============================================================
# cppinfer 静态库
# ============================================================

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

set(CPPINFER_LIB_SOURCES
    src/core/tensor.cpp
    src/core/config.cpp
    src/core/tokenizer.cpp
    src/io/safetensors_reader.cpp
)

add_library(cppinfer_lib STATIC ${CPPINFER_LIB_SOURCES})

# 确保 ICU 编译安装完成后再编译 cppinfer
add_dependencies(cppinfer_lib icu_external)

# ICU 头文件目录
target_include_directories(cppinfer_lib PUBLIC
    ${ICU_INSTALL_DIR}/include
)

# ICU 静态链接
target_link_libraries(cppinfer_lib PUBLIC
    ICU::i18n
    ICU::uc
    ICU::data
)

target_compile_options(cppinfer_lib PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# ============================================================
# 可执行文件
# ============================================================

add_executable(cppinfer src/main.cpp)

target_link_libraries(cppinfer PRIVATE
    cppinfer_lib
)

target_compile_options(cppinfer PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

# ============================================================
# 测试
# ============================================================

enable_testing()

add_executable(cppinfer_tests
    tests/test_main.cpp
    tests/test_tensor.cpp
    tests/test_config.cpp
    tests/test_safetensors.cpp
    tests/test_log.cpp
)

target_link_libraries(cppinfer_tests PRIVATE
    cppinfer_lib
)

target_compile_options(cppinfer_tests PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

add_test(NAME cppinfer_tests COMMAND cppinfer_tests)
