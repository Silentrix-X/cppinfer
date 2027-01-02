#pragma once

#include <string>
#include <filesystem>
#include <fstream>
#include <cstdint>

namespace test_utils {

// 创建一个唯一的临时目录，返回其路径
inline std::string make_temp_dir(const std::string& prefix) {
    static uint64_t counter = 0;
    std::string name = prefix + "_" + std::to_string(++counter);
    std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::filesystem::create_directories(path);
    return path;
}

// 写入文本文件
inline void write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs << content;
}

} // namespace test_utils