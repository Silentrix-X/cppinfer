#include "cppinfer/io/safetensors_reader.hpp"

#include <array>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppinfer::io {

uint64_t read_header_length(const std::string& file_path) {
    // 1. 以二进制方式打开文件
    std::ifstream file(file_path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("Failed to open safetensors file");
    }

    // 2. 读取前 8 个字节
    std::array<uint8_t, 8> bytes{};

    file.read(
        reinterpret_cast<char*>(bytes.data()),
        bytes.size()
    );

    if (!file) {
        throw std::runtime_error("Failed to read header length");
    }

    // 3. 按小端序解析 uint64_t
    uint64_t header_length = 0;

    for (size_t i = 0; i < bytes.size(); ++i) {
        header_length |= static_cast<uint64_t>(bytes[i]) << (i * 8);
    }

    return header_length;
}

std::string read_header(const std::string& file_path) {
    // 1. 获取 Header 长度
    uint64_t header_length = read_header_length(file_path);

    // 2. 重新打开文件
    std::ifstream file(file_path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("Failed to open safetensors file");
    }

    // 3. 跳过前 8 字节
    file.seekg(8, std::ios::beg);

    if (!file) {
        throw std::runtime_error("Failed to seek header");
    }

    // 4. 创建字符串，准备存放 Header
    std::string header(static_cast<size_t>(header_length), '\0');

    // 5. 读取 Header
    file.read(header.data(),static_cast<std::streamsize>(header.size()));

    if (!file) {
        throw std::runtime_error("Failed to read header");
    }

    return header;
}

nlohmann::json read_header_json(const std::string& file_path) {
    std::string header = read_header(file_path);

    try {
        return nlohmann::json::parse(header);
    } catch (const nlohmann::json::parse_error& e) {
        throw std::runtime_error(
            std::string("Failed to parse safetensors header: ") + e.what()
        );
    }
}

std::vector<TensorInfo> read_tensor_infos(const std::string& file_path) {
    auto header = read_header_json(file_path);

    std::vector<TensorInfo> infos;

    for (auto it = header.begin(); it != header.end(); ++it) {
        const std::string& name = it.key();

        // 跳过特殊元数据
        if (name == "__metadata__") {
            continue;
        }

        const auto& tensor = it.value();

        TensorInfo info;

        info.name = name;
        info.dtype = tensor.at("dtype").get<std::string>();
        info.shape = tensor.at("shape").get<std::vector<int>>();

        auto offsets = tensor.at("data_offsets")
                           .get<std::vector<uint64_t>>();

        if (offsets.size() != 2 || offsets[0] > offsets[1]) {
            throw std::runtime_error("Invalid tensor data_offsets");
        }

        info.data_begin = offsets[0];
        info.data_end = offsets[1];

        infos.push_back(std::move(info));
    }

    return infos;
}

std::vector<uint8_t> read_tensor_data(const std::string& file_path, const TensorInfo& info) {
    // 1. 计算 Tensor 在文件中的真实偏移
    uint64_t header_length = read_header_length(file_path);

    uint64_t file_offset = 8 + header_length + info.data_begin;

    // 2. 计算需要读取的数据大小
    uint64_t data_size = info.data_end - info.data_begin;

    // 3. 打开文件
    std::ifstream file(file_path, std::ios::binary);

    if (!file.is_open()) {
        throw std::runtime_error("Failed to open safetensors file");
    }

    // 4. 定位到 Tensor 数据
    file.seekg(
        static_cast<std::streamoff>(file_offset),
        std::ios::beg
    );

    if (!file) {
        throw std::runtime_error("Failed to seek tensor data");
    }

    // 5. 分配内存
    std::vector<uint8_t> data(static_cast<size_t>(data_size));

    // 6. 读取数据
    file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(data.size())
    );

    if (!file) {
        throw std::runtime_error("Failed to read tensor data");
    }

    return data;
}

cppinfer::core::Tensor load_tensor(const std::string& file_path ,const TensorInfo& info) {
    using namespace cppinfer::core;

    // 1. 将文件中的 dtype 转换成 Tensor 的 DType
    DType dtype;

    if (info.dtype == "F32") {
        dtype = DType::F32;
    } else if (info.dtype == "BF16") {
        dtype = DType::BF16;
    } else if (info.dtype == "F16") {
        dtype = DType::F16;
    } else {
        throw std::runtime_error("Unsupported tensor dtype: " + info.dtype);
    }

    // 2. 创建 Tensor
    Tensor tensor(info.shape, dtype);

    // 3. 读取原始权重数据
    std::vector<uint8_t> data = read_tensor_data(file_path, info);

    // 4. 检查数据大小
    if (data.size() != tensor.get_data_size()) {
        throw std::runtime_error("Tensor data size mismatch");
    }

    // 5. 复制原始数据
    std::memcpy(tensor.data_ptr(), data.data(), data.size());

    return tensor;
}

cppinfer::core::Tensor load_tensor(const std::string& file_path, const std::string& tensor_name) {
    // 1. 获取所有 Tensor 元信息
    auto infos = read_tensor_infos(file_path);

    // 2. 查找指定 Tensor
    for (const auto& info : infos) {
        if (info.name == tensor_name) {
            // 3. 找到后直接加载
            return load_tensor(file_path, info);
        }
    }

    // 4. 没找到则抛出异常
    throw std::runtime_error(
        "Tensor not found: " + tensor_name
    );
}

}