#include <nlohmann/json.hpp>
#include <cppinfer/common/log.hpp>
#include <cppinfer/core/config.hpp>
#include <cppinfer/core/tensor.hpp>
#include <cppinfer/io/safetensors_reader.hpp>
#include<string>
#include<iostream>
#include <fstream>
using namespace std;
using namespace cppinfer::core;
using json = nlohmann::json;

int main() {

    const std::string file_path = "./model/Qwen2.5-0.5B-Instruct/model.safetensors";

    std::vector<std::string> names = {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight"
    };

    auto infos = cppinfer::io::read_tensor_infos(file_path);

    for (const auto& name : names) {
        for (const auto& info : infos) {
            if (info.name == name) {
                std::cout << info.name << "\n";
                std::cout << "Shape: ";
                for (auto dim : info.shape) {
                    std::cout << dim << " ";
                }
                std::cout << "\n\n";
                break;
            }
        }
    }

    return 0;
}
