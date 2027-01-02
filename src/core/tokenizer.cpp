#include "cppinfer/core/tokenizer.hpp"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace cppinfer::core {

Tokenizer::Tokenizer(const std::string& model_dir) {
    load_vocab(model_dir);
    load_merges(model_dir);
     init_byte_level();
}

void Tokenizer::load_merges(const std::string& model_dir) {
    std::string file_path = model_dir + "/tokenizer.json";

    std::ifstream file(file_path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Failed to open tokenizer.json: " + file_path
        );
    }

    nlohmann::json tokenizer;
    file >> tokenizer;

    const auto& merges = tokenizer["model"]["merges"];

    for (size_t i = 0; i < merges.size(); ++i) {
        std::string merge = merges[i].get<std::string>();

        bpe_ranks_[merge] = static_cast<int>(i);
    }
}

void Tokenizer::load_vocab(const std::string& model_dir) {
    std::string file_path = model_dir + "/tokenizer.json";

    std::ifstream file(file_path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Failed to open tokenizer.json: " + file_path
        );
    }

    nlohmann::json tokenizer;
    file >> tokenizer;

    // 读取 BPE 基础词表
    const auto& vocab = tokenizer["model"]["vocab"];

    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const std::string& token = it.key();
        int id = it.value().get<int>();

        vocab_[token] = id;
        id_to_token_[id] = token;
    }

    // 读取额外添加的 Token
    const auto& added_tokens = tokenizer["added_tokens"];

    for (const auto& item : added_tokens) {
        std::string token = item["content"].get<std::string>();
        int id = item["id"].get<int>();

        vocab_[token] = id;
        id_to_token_[id] = token;
    }
}

std::string utf8_encode(int codepoint) {
    std::string result;

    if (codepoint <= 0x7F) {
        // 1 字节 UTF-8
        result.push_back(static_cast<char>(codepoint));
    }
    else if (codepoint <= 0x7FF) {
        // 2 字节 UTF-8
        result.push_back(static_cast<char>(
            0xC0 | (codepoint >> 6)
        ));

        result.push_back(static_cast<char>(
            0x80 | (codepoint & 0x3F)
        ));
    }
    else if (codepoint <= 0xFFFF) {
        // 3 字节 UTF-8
        result.push_back(static_cast<char>(
            0xE0 | (codepoint >> 12)
        ));

        result.push_back(static_cast<char>(
            0x80 | ((codepoint >> 6) & 0x3F)
        ));

        result.push_back(static_cast<char>(
            0x80 | (codepoint & 0x3F)
        ));
    }
    else if (codepoint <= 0x10FFFF) {
        // 4 字节 UTF-8
        result.push_back(static_cast<char>(
            0xF0 | (codepoint >> 18)
        ));

        result.push_back(static_cast<char>(
            0x80 | ((codepoint >> 12) & 0x3F)
        ));

        result.push_back(static_cast<char>(
            0x80 | ((codepoint >> 6) & 0x3F)
        ));

        result.push_back(static_cast<char>(
            0x80 | (codepoint & 0x3F)
        ));
    }
    else {
        throw std::invalid_argument("Invalid Unicode codepoint");
    }

    return result;
}

void Tokenizer::init_byte_level() {
    std::vector<int> bs;

    // 1. 收集保留原始可见字符的字节
    for (int i = 33; i <= 126; ++i) {
        bs.push_back(i);
    }

    for (int i = 161; i <= 172; ++i) {
        bs.push_back(i);
    }

    for (int i = 174; i <= 255; ++i) {
        bs.push_back(i);
    }

    // 2. 建立字节到 Unicode 码点的映射
    std::vector<int> cs = bs;

    int extra = 0;

    for (int b = 0; b < 256; ++b) {
        bool found = false;

        for (int value : bs) {
            if (value == b) {
                found = true;
                break;
            }
        }

        if (!found) {
            bs.push_back(b);
            cs.push_back(256 + extra);
            ++extra;
        }
    }

    // 3. 生成双向映射
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string encoded = utf8_encode(cs[i]);

        byte_encoder_[bs[i]] = encoded;
        byte_decoder_[encoded] = static_cast<uint8_t>(bs[i]);
    }
}

size_t Tokenizer::get_vocab_size() const {
    return vocab_.size();
}

size_t Tokenizer::get_merge_count() const {
    return bpe_ranks_.size();
}

std::string Tokenizer::encode_byte(uint8_t byte) const {
    return byte_encoder_[byte];
}

uint8_t Tokenizer::decode_byte(const std::string& token) const {
    auto it = byte_decoder_.find(token);

    if (it == byte_decoder_.end()) {
        throw std::invalid_argument("Unknown ByteLevel token");
    }

    return it->second;
}

std::string Tokenizer::byte_level_encode(const std::string& text) const {
    std::string result;

    for (unsigned char byte : text) {
        result += byte_encoder_[byte];
    }

    return result;
}

std::string Tokenizer::byte_level_decode(const std::string& text) const {
    std::string result;

    for (size_t i = 0; i < text.size();) {
        // 当前 UTF-8 字符的字节长度
        unsigned char first = static_cast<unsigned char>(text[i]);

        size_t char_length = 1;

        if ((first & 0xE0) == 0xC0) {
            char_length = 2;
        } else if ((first & 0xF0) == 0xE0) {
            char_length = 3;
        } else if ((first & 0xF8) == 0xF0) {
            char_length = 4;
        }

        std::string token = text.substr(i, char_length);

        auto it = byte_decoder_.find(token);

        if (it == byte_decoder_.end()) {
            throw std::invalid_argument("Unknown ByteLevel token");
        }

        result.push_back(static_cast<char>(it->second));

        i += char_length;
    }

    return result;
}

int Tokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);

    if (it == vocab_.end()) {
        throw std::runtime_error("Token not found: " + token);
    }

    return it->second;
}

std::string Tokenizer::id_to_token(int id) const {
    auto it = id_to_token_.find(id);

    if (it == id_to_token_.end()) {
        throw std::runtime_error("Token ID not found: " + std::to_string(id));
    }

    return it->second;
}

std::vector<std::string> Tokenizer::apply_bpe(const std::vector<std::string>& tokens) const {
    std::vector<std::string> result = tokens;

    while (result.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_index = result.size();

        // 找出 Rank 最小的相邻组合
        for (size_t i = 0; i + 1 < result.size(); ++i) {
            std::string merge = result[i] + " " + result[i + 1];

            auto it = bpe_ranks_.find(merge);

            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_index = i;
            }
        }

        // 没有可以合并的组合
        if (best_index == result.size()) {
            break;
        }

        // 合并选中的两个 Token
        result[best_index] += result[best_index + 1];

        result.erase(result.begin() + best_index + 1);
    }

    return result;
}

}