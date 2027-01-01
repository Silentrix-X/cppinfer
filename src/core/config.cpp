#include "cppinfer/core/config.hpp" 

#include <filesystem>   // C++17: std::filesystem
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace cppinfer::core {

namespace{

using json = nlohmann::json;

int64_t require_int(const json& j, const char* key) {
    if (!j.contains(key)) {   // nlohmann::json 的 API，不是标准库语法
        throw std::runtime_error(std::string("missing required config field: ") + key);
    }
    if (!j.at(key).is_number_integer()) {
        throw std::runtime_error(std::string("config field must be integer: ") + key);
    }
    return j.at(key).get<int64_t>();
}

double require_number(const json& j, const char* key) {
    if (!j.contains(key)) {
        throw std::runtime_error(std::string("missing required config field: ") + key);
    }
    if (!j.at(key).is_number()) {
        throw std::runtime_error(std::string("config field must be number: ") + key);
    }
    return j.at(key).get<double>();
}

bool require_bool(const json& j, const char* key) {
    if (!j.contains(key)) {
        throw std::runtime_error(std::string("missing required config field: ") + key);
    }
    if (!j.at(key).is_boolean()) {
        throw std::runtime_error(std::string("config field must be boolean: ") + key);
    }
    return j.at(key).get<bool>();
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("failed to open file: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
} 


}



ModelConfig load_model_config(const std::string& model_dir){
    
    std::filesystem::path dir(model_dir);
    if (!std::filesystem::exists(dir)) {
        throw std::runtime_error("model directory does not exist: " + dir.string());
    }
    if (!std::filesystem::is_directory(dir)) {
        throw std::runtime_error("model path is not a directory: " + dir.string());
    }

    std::filesystem::path config_path = dir / "config.json";   // C++17: path 的 operator/
    if (!std::filesystem::exists(config_path)) {
        throw std::runtime_error("config.json not found: " + config_path.string());
    }

    const std::string text = read_text_file(config_path);

    json j;
    try {
        j = json::parse(text);
    } catch (const json::parse_error& e) {
        throw std::runtime_error("invalid JSON in config.json: " + std::string(e.what()));
    }

    if (!j.is_object()) {
        throw std::runtime_error("config.json root must be a JSON object");
    }

    ModelConfig cfg;
    cfg.hidden_size = require_int(j, "hidden_size");
    cfg.intermediate_size = require_int(j, "intermediate_size");
    cfg.num_hidden_layers = require_int(j, "num_hidden_layers");
    cfg.num_attention_heads = require_int(j, "num_attention_heads");
    cfg.num_key_value_heads = require_int(j, "num_key_value_heads");
    if (cfg.num_attention_heads == 0 || cfg.hidden_size % cfg.num_attention_heads != 0) {
        throw std::runtime_error("invalid attention head configuration");
    }
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    cfg.vocab_size = require_int(j, "vocab_size");
    cfg.max_position_embeddings = require_int(j, "max_position_embeddings");
    cfg.rms_norm_eps = require_number(j, "rms_norm_eps");
    cfg.rope_theta = require_number(j, "rope_theta");
    cfg.tie_word_embeddings = require_bool(j, "tie_word_embeddings");
    return cfg;

}



}