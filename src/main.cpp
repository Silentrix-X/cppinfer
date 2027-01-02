#include "nlohmann/json.hpp"
#include "cppinfer/common/log.hpp"
#include "cppinfer/core/config.hpp"
#include "cppinfer/core/tensor.hpp"
#include "cppinfer/core/tokenizer.hpp"
#include "cppinfer/io/safetensors_reader.hpp"
#include <string>
#include <iostream>
#include <fstream>
#include <unicode/regex.h>
#include <unicode/unistr.h>
using namespace std;
using namespace cppinfer::core;
using json = nlohmann::json;
std::string MODEL_DIR = "./model/Qwen2.5-0.5B-Instruct/";

int main() {
    Tokenizer tokenizer(MODEL_DIR);

    auto parts = tokenizer.pre_tokenize(
        "Hello world! 你好，世界！"
    );

    for (size_t i = 0; i < parts.size(); ++i) {
        std::cout << "Part " << i
                << ": [" << parts[i] << "]\n";
    }
    std::string text1 = "\xC3\xA9";       // é，单个码点
    std::string text2 = "e\xCC\x81";      // e + 组合重音符

    std::string result1 = tokenizer.normalize(text1);
    std::string result2 = tokenizer.normalize(text2);

    std::cout << "Original 1: " << text1 << '\n';
    std::cout << "Original 2: " << text2 << '\n';

    std::cout << "Normalized 1: " << result1 << '\n';
    std::cout << "Normalized 2: " << result2 << '\n';

    std::cout << "Equal: "
            << (result1 == result2 ? "true" : "false")
            << '\n';

    auto tokens = tokenizer.encode_piece("Hello");

    std::cout << "===== Hello =====\n";

    for (const auto& token : tokens) {
        std::cout << "[" << token << "] "
                << tokenizer.token_to_id(token) << '\n';
    }

    auto tokens2 = tokenizer.encode_piece(" world");

    std::cout << "===== world =====\n";

    for (const auto& token : tokens2) {
        std::cout << "[" << token << "] "
                << tokenizer.token_to_id(token) << '\n';
    }

    std::vector<std::string> texts = {
        "Hello world!",
        "I love programming.",
        "你好，世界！",
        "Hello, 你好!"
    };

    for (const auto& text : texts) {
        auto ids = tokenizer.encode(text);

        std::cout << text << " -> [";

        for (size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << ids[i];
        }

        std::cout << "]\n";
    }
    for (const auto& token : tokenizer.get_added_tokens()) {
        std::cout << token.content
                << " | ID: " << token.id
                << " | Special: " << token.special
                << " | Normalized: " << token.normalized
                << std::endl;
    }

    for (const auto& text : texts) {
        auto ids = tokenizer.encode(text);
        auto decoded = tokenizer.decode(ids);

        std::cout << "Original: " << text << std::endl;
        std::cout << "Decoded:  " << decoded << std::endl;
        std::cout << "Match:    " << (text == decoded) << std::endl;
        std::cout << std::endl;
    }

std::string chat_text =
    "<|im_start|>user\n"
    "你好，你是谁？<|im_end|>\n"
    "<|im_start|>assistant\n"
    "我是一个 AI 助手。<|im_end|>";

auto ids = tokenizer.encode(chat_text);

// 输出 Token IDs
std::cout << "===== Encoded IDs =====" << std::endl;

for (int id : ids) {
    std::cout << id << " ";
}

std::cout << std::endl << std::endl;

// 完整 Decode
std::cout << "===== Decoded Text =====" << std::endl;
std::cout << tokenizer.decode(ids) << std::endl;

// 跳过 Special Tokens
std::cout << std::endl;
std::cout << "===== Skip Special Tokens =====" << std::endl;
std::cout << tokenizer.decode(ids, true) << std::endl;

    return 0;
}
