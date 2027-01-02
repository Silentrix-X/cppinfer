#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <array>
#include <cstdint>
#include <memory>

#include <unicode/regex.h>

namespace cppinfer::core {

struct AddedToken {
    std::string content;
    int id;
    bool special;
    bool normalized;
};


class Tokenizer {
public:

    struct TokenizerSegment {
        std::string text;
        int added_token_id = -1;

        bool is_added_token() const {
            return added_token_id >= 0;
        }
    };

    explicit Tokenizer(const std::string& model_dir);

    size_t get_vocab_size() const;

    size_t get_merge_count() const;

    const std::vector<AddedToken>& get_added_tokens() const;

    std::string encode_byte(uint8_t byte) const;

    uint8_t decode_byte(const std::string& token) const;

    std::string byte_level_encode(const std::string& text) const;

    std::string byte_level_decode(const std::string& text) const;

    int token_to_id(const std::string& token) const;

    std::string id_to_token(int id) const;

    std::vector<std::string> apply_bpe(const std::vector<std::string>& tokens) const;

    std::string normalize(const std::string& text) const;

    std::vector<std::string> pre_tokenize(const std::string& text) const;

    std::vector<std::string> encode_piece(const std::string& piece) const;

    std::vector<int> encode(const std::string& text) const;

    std::string decode(const std::vector<int>& ids, bool skip_special_tokens = false) const;

private:
    // Token 字符串 -> Token ID
    std::unordered_map<std::string, int> vocab_;

    // Token ID -> Token 字符串
    std::unordered_map<int, std::string> id_to_token_;

    // BPE 合并规则：规则字符串 -> 优先级
    std::unordered_map<std::string, int> bpe_ranks_;

    // 原始字节 -> ByteLevel 字符
    std::array<std::string, 256> byte_encoder_;

    // ByteLevel 字符 -> 原始字节
    std::unordered_map<std::string, uint8_t> byte_decoder_;

    // ICU 预分词正则
    std::unique_ptr<icu::RegexPattern> pre_tokenizer_pattern_;

    std::vector<AddedToken> added_tokens_;

    bool use_nfc_normalizer_ = false;

    void load_merges(const std::string& model_dir);

    void load_vocab(const std::string& model_dir);

    void init_byte_level();

    void init_normalizer(const std::string& model_dir);

    void init_pre_tokenizer(const std::string& model_dir);

    std::vector<TokenizerSegment> split_added_tokens(const std::string& text) const;

};

}