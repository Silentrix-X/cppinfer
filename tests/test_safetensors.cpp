#include "test_framework.hpp"
#include "test_utils.hpp"

#include <cppinfer/io/safetensors_reader.hpp>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cppinfer::io;
using namespace cppinfer::core;

namespace {

using json = nlohmann::json;

// 构造一个合法的 safetensors 文件：
//   [8 字节 header 长度][header JSON][数据区]
// 返回文件路径
std::string make_safetensors(const std::string& path,
                             const std::vector<std::string>& tensor_names,
                             const std::vector<std::vector<float>>& float_values,
                             const std::string& dtype) {
    // 收集元信息
    std::vector<TensorInfo> infos;
    for (size_t i = 0; i < tensor_names.size(); ++i) {
        TensorInfo info;
        info.name = tensor_names[i];
        info.dtype = dtype;

        // 每个 tensor 的形状固定为 [N]，N = 元素数
        size_t n = float_values[i].size();
        info.shape = {static_cast<int>(n)};

        if (dtype != "F32" && dtype != "BF16" && dtype != "F16") {
            throw std::runtime_error("unknown dtype: " + dtype);
        }

        info.data_begin = 0;  // 稍后计算
        info.data_end = 0;

        infos.push_back(info);
    }

    // 计算数据区总大小，并按顺序分配偏移
    uint64_t offset = 0;
    for (auto& info : infos) {
        size_t n = 1;
        for (int d : info.shape) n *= static_cast<size_t>(d);
        size_t bytes = n * (info.dtype == "F32" ? 4 : 2);
        info.data_begin = offset;
        info.data_end = offset + bytes;
        offset += bytes;
    }

    // 构造 header JSON
    json header;
    for (const auto& info : infos) {
        json entry;
        entry["dtype"] = info.dtype;
        entry["shape"] = info.shape;
        entry["data_offsets"] = {info.data_begin, info.data_end};
        header[info.name] = entry;
    }

    std::string header_str = header.dump();

    // 写入文件
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("cannot open file: " + path);
    }

    // 8 字节 header 长度（小端）
    uint64_t header_len = header_str.size();
    char header_bytes[8];
    for (int i = 0; i < 8; ++i) {
        header_bytes[i] = static_cast<char>((header_len >> (i * 8)) & 0xFF);
    }
    ofs.write(header_bytes, 8);

    // header JSON
    ofs.write(header_str.data(), header_str.size());

    // 数据区
    for (size_t i = 0; i < tensor_names.size(); ++i) {
        const auto& values = float_values[i];
        if (dtype == "F32") {
            for (float v : values) {
                uint32_t bits;
                std::memcpy(&bits, &v, sizeof(bits));
                char bytes[4];
                for (int b = 0; b < 4; ++b) {
                    bytes[b] = static_cast<char>((bits >> (b * 8)) & 0xFF);
                }
                ofs.write(bytes, 4);
            }
        } else {  // BF16 / F16
            for (float v : values) {
                uint32_t bits;
                std::memcpy(&bits, &v, sizeof(bits));
                uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
                char bytes[2];
                bytes[0] = static_cast<char>(bf16 & 0xFF);
                bytes[1] = static_cast<char>((bf16 >> 8) & 0xFF);
                ofs.write(bytes, 2);
            }
        }
    }

    return path;
}

} // namespace

// ---------------- header 读取 ----------------

TEST(safetensors_read_header_length) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f, 2.0f, 3.0f}}, "F32");

    uint64_t header_len = read_header_length(path);
    // header 应该是 JSON 字符串的字节数
    EXPECT_TRUE(header_len > 0);

    // 读取 header 内容，验证其可以解析
    std::string header = read_header(path);
    EXPECT_TRUE(header.size() == header_len);

    json parsed = json::parse(header);
    EXPECT_TRUE(parsed.contains("weight"));
}

TEST(safetensors_read_header_json) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight", "bias"}, {{1.0f}, {2.0f}}, "F32");

    json header = read_header_json(path);

    EXPECT_TRUE(header.contains("weight"));
    EXPECT_TRUE(header.contains("bias"));

    auto& weight_meta = header["weight"];
    EXPECT_EQ(weight_meta["dtype"], "F32");
    auto shape = weight_meta["shape"].get<std::vector<int>>();
    EXPECT_EQ(shape.size(), 1u);
    EXPECT_EQ(shape[0], 1);

    auto offsets = weight_meta["data_offsets"].get<std::vector<uint64_t>>();
    EXPECT_EQ(offsets.size(), 2u);
    EXPECT_EQ(offsets[0], 0u);
    EXPECT_EQ(offsets[1], 4u);  // 1 个 float = 4 字节
}

// ---------------- tensor 信息读取 ----------------

TEST(safetensors_read_tensor_infos) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight", "bias"}, {{1.0f, 2.0f}, {3.0f}}, "F32");

    auto infos = read_tensor_infos(path);

    EXPECT_EQ(infos.size(), 2u);

    // JSON 对象按键名排序，bias 在前
    // 写入时按传入顺序分配偏移：weight 占 0..8，bias 占 8..12
    EXPECT_EQ(infos[0].name, "bias");
    EXPECT_EQ(infos[0].dtype, "F32");
    EXPECT_EQ(infos[0].shape.size(), 1u);
    EXPECT_EQ(infos[0].shape[0], 1);
    EXPECT_EQ(infos[0].data_begin, 8u);
    EXPECT_EQ(infos[0].data_end, 12u);

    EXPECT_EQ(infos[1].name, "weight");
    EXPECT_EQ(infos[1].dtype, "F32");
    EXPECT_EQ(infos[1].shape.size(), 1u);
    EXPECT_EQ(infos[1].shape[0], 2);
    EXPECT_EQ(infos[1].data_begin, 0u);
    EXPECT_EQ(infos[1].data_end, 8u);
}

// ---------------- tensor 数据读取 ----------------

TEST(safetensors_read_tensor_data) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f, 2.0f, 3.0f, 4.0f}}, "F32");

    auto infos = read_tensor_infos(path);
    auto data = read_tensor_data(path, infos[0]);

    // 4 个 float = 16 字节
    EXPECT_EQ(data.size(), 16u);

    float expected[] = {1.0f, 2.0f, 3.0f, 4.0f};
    float* values = reinterpret_cast<float*>(data.data());
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(values[i], expected[i]);
    }
}

TEST(safetensors_read_tensor_data_bf16) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f, 2.0f}}, "BF16");

    auto infos = read_tensor_infos(path);

    // BF16 每个元素 2 字节
    EXPECT_EQ(infos[0].data_begin, 0u);
    EXPECT_EQ(infos[0].data_end, 4u);  // 2 个元素 * 2 字节

    auto data = read_tensor_data(path, infos[0]);
    EXPECT_EQ(data.size(), 4u);

    // 解析 BF16：每个元素 2 字节，高 16 位是 f32 的高 16 位
    uint16_t bits;
    std::memcpy(&bits, data.data(), 2);
    float value;
    uint32_t f32 = static_cast<uint32_t>(bits) << 16;
    std::memcpy(&value, &f32, sizeof(value));
    EXPECT_EQ(value, 1.0f);
}

// ---------------- load_tensor ----------------

TEST(safetensors_load_tensor) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f, 2.0f, 3.0f}}, "F32");

    auto tensor = load_tensor(path, "weight");

    EXPECT_EQ(tensor.get_dtype(), DType::F32);
    EXPECT_EQ(tensor.get_numel(), 3u);

    float v = tensor[0];
    EXPECT_EQ(v, 1.0f);

    // 通过 data_ptr 直接读取原始字节
    float* ptr = static_cast<float*>(tensor.data_ptr());
    EXPECT_EQ(ptr[0], 1.0f);
    EXPECT_EQ(ptr[1], 2.0f);
    EXPECT_EQ(ptr[2], 3.0f);
}

TEST(safetensors_load_tensor_bf16) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f, 2.0f, 3.0f, 4.0f}}, "BF16");

    auto tensor = load_tensor(path, "weight");

    EXPECT_EQ(tensor.get_dtype(), DType::BF16);
    EXPECT_EQ(tensor.get_numel(), 4u);

    float v = tensor[0];
    EXPECT_EQ(v, 1.0f);
}

TEST(safetensors_load_tensor_missing_name) {
    std::string path = test_utils::make_temp_dir("st") + "/model.safetensors";
    make_safetensors(path, {"weight"}, {{1.0f}}, "F32");

    EXPECT_THROW(load_tensor(path, "nonexistent"), std::runtime_error);
}

// ---------------- 文件不存在 ----------------

TEST(safetensors_file_not_found) {
    std::string path = "/no/such/file.safetensors";

    EXPECT_THROW(read_header_length(path), std::runtime_error);
    EXPECT_THROW(read_header(path), std::runtime_error);
    EXPECT_THROW(read_header_json(path), std::runtime_error);
    EXPECT_THROW(read_tensor_infos(path), std::runtime_error);
}

TEST(safetensors_invalid_json) {
    // 写入一个非法 JSON 作为 header
    std::string path = test_utils::make_temp_dir("st") + "/bad.safetensors";

    std::ofstream ofs(path, std::ios::binary);
    std::string bad = "{not valid json";
    uint64_t len = bad.size();
    char header_bytes[8];
    for (int i = 0; i < 8; ++i) {
        header_bytes[i] = static_cast<char>((len >> (i * 8)) & 0xFF);
    }
    ofs.write(header_bytes, 8);
    ofs.write(bad.data(), bad.size());
    ofs.close();

    EXPECT_THROW(read_header_json(path), std::runtime_error);
}
