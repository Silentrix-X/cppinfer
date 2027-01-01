# pragma once

#include <string>
#include <cstdint>

namespace cppinfer::core{

struct ModelConfig {
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t num_hidden_layers = 0;
    int64_t num_attention_heads = 0;
    int64_t num_key_value_heads = 0;
    int64_t vocab_size = 0;
    int64_t max_position_embeddings = 0;
    size_t head_dim;
    double rms_norm_eps = 0.0;
    double rope_theta = 0.0;
    bool tie_word_embeddings = false;
};

ModelConfig load_model_config(const std::string& model_dir);

}//namespace cppinfer::core