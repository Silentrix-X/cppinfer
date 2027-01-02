#include "test_framework.hpp"
#include "test_utils.hpp"

#include <cppinfer/core/config.hpp>

#include <filesystem>
#include <fstream>
#include <string>

using namespace cppinfer::core;

namespace {

// 写入一个 config.json 到临时目录，返回该目录
std::string make_config_dir(const std::string& json) {
    std::string dir = test_utils::make_temp_dir("cfg");
    std::string path = dir + "/config.json";
    std::ofstream ofs(path);
    ofs << json;
    return dir;
}

} // namespace

TEST(config_load_valid) {
    std::string dir = make_config_dir(R"({
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": false
    })");

    ModelConfig cfg = load_model_config(dir);

    EXPECT_EQ(cfg.hidden_size, 896);
    EXPECT_EQ(cfg.intermediate_size, 4864);
    EXPECT_EQ(cfg.num_hidden_layers, 24);
    EXPECT_EQ(cfg.num_attention_heads, 14);
    EXPECT_EQ(cfg.num_key_value_heads, 2);
    EXPECT_EQ(cfg.vocab_size, 151936);
    EXPECT_EQ(cfg.max_position_embeddings, 32768);
    EXPECT_EQ(cfg.head_dim, 64u);  // 896 / 14
    EXPECT_NEAR(cfg.rms_norm_eps, 1e-6, 1e-12);
    EXPECT_NEAR(cfg.rope_theta, 1000000.0, 1.0);
    EXPECT_FALSE(cfg.tie_word_embeddings);
}

TEST(config_head_dim_divides) {
    std::string dir = make_config_dir(R"({
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": true
    })");

    ModelConfig cfg = load_model_config(dir);
    EXPECT_EQ(cfg.head_dim, 64u);  // 1024 / 16
    EXPECT_TRUE(cfg.tie_word_embeddings);
}

TEST(config_missing_field) {
    // 缺少 hidden_size
    std::string dir = make_config_dir(R"({
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false
    })");

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_wrong_type) {
    // hidden_size 是字符串而不是整数
    std::string dir = make_config_dir(R"({
        "hidden_size": "not_an_int",
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false
    })");

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_invalid_json) {
    std::string dir = make_config_dir("{not valid json}");
    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_non_object_root) {
    std::string dir = make_config_dir("[1, 2, 3]");
    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

// 边界：num_attention_heads = 0 或 hidden_size 不能整除
TEST(config_invalid_head_count) {
    std::string dir = make_config_dir(R"({
        "hidden_size": 100,
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 0,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false
    })");

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_hidden_size_not_divisible) {
    std::string dir = make_config_dir(R"({
        "hidden_size": 100,
        "intermediate_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 7,  // 100 % 7 != 0
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false
    })");

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_default_values) {
    // 使用非默认值但合法的配置
    std::string dir = make_config_dir(R"({
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "vocab_size": 1000,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true
    })");

    ModelConfig cfg = load_model_config(dir);
    EXPECT_EQ(cfg.head_dim, 64u);  // 512 / 8
    EXPECT_TRUE(cfg.tie_word_embeddings);
}

TEST(config_directory_invalid) {
    EXPECT_THROW(load_model_config("/does/not/exist/anywhere"), std::runtime_error);
}

TEST(config_file_without_ext) {
    std::string dir = test_utils::make_temp_dir("cfg_no_ext");
    std::string path = dir + "/config";  // 没有 .json 扩展名
    std::ofstream ofs(path);
    ofs << R"({"hidden_size": 64})";

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}

TEST(config_missing_header_fields) {
    // 缺少 tie_word_embeddings
    std::string dir = make_config_dir(R"({
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "vocab_size": 1000,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0
    })");

    EXPECT_THROW(load_model_config(dir), std::runtime_error);
}