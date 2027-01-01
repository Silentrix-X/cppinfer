#pragma once

#include <cstdint>
#include <string>
#include <nlohmann/json.hpp>
#include "cppinfer/core/tensor.hpp"

namespace cppinfer::io {

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int> shape;

    uint64_t data_begin;
    uint64_t data_end;
};

uint64_t read_header_length(const std::string& file_path);

std::string read_header(const std::string& file_path);

nlohmann::json read_header_json(const std::string& file_path);

std::vector<TensorInfo> read_tensor_infos(const std::string& file_path);

std::vector<uint8_t> read_tensor_data(const std::string& file_path, const TensorInfo& info);

cppinfer::core::Tensor load_tensor(const std::string& file_path,const TensorInfo& info);

cppinfer::core::Tensor load_tensor(const std::string& file_path, const std::string& tensor_name);

}