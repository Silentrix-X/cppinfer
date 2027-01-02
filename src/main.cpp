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

    const std::string model_dir = "./model/Qwen2.5-0.5B-Instruct";

std::ifstream file(model_dir + "/tokenizer.json");

if (!file.is_open()) {
    throw std::runtime_error("Failed to open tokenizer.json");
}

nlohmann::json tokenizer;
file >> tokenizer;
std::cout << "\n===== Tokenizer Model =====\n";

const auto& model = tokenizer["model"];

for (auto it = model.begin(); it != model.end(); ++it) {
    std::cout << it.key() << ": ";

    if (it.value().is_object()) {
        std::cout << "object\n";
    } else if (it.value().is_array()) {
        std::cout << "array, size = " << it.value().size() << "\n";
    } else {
        std::cout << it.value().dump() << "\n";
    }
}
nlohmann::json tokenizer_config;
std::ifstream config_file(model_dir + "/tokenizer_config.json");
config_file >> tokenizer_config;

std::cout << "===== Special Tokens =====\n";

for (const auto& key : {
    "bos_token",
    "eos_token",
    "unk_token",
    "pad_token",
    "add_bos_token",
    "add_eos_token"
}) {
    if (tokenizer_config.contains(key)) {
        std::cout << key << ": "
                  << tokenizer_config[key].dump()
                  << '\n';
    }
}
    return 0;
}
