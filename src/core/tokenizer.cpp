#include "cppinfer/core/tokenizer.hpp"

#include <fstream>
#include <stdexcept>
#include <limits>
#include <unicode/unistr.h>
#include <unicode/parseerr.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>

#include <nlohmann/json.hpp>

namespace cppinfer::core {

Tokenizer::Tokenizer(const std::string& model_dir) {
    load_vocab(model_dir);
    load_merges(model_dir);
    init_byte_level();
    init_normalizer(model_dir);
    init_pre_tokenizer(model_dir);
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
        bool special = item.value("special", false);
        bool normalized = item.value("normalized", true);

        vocab_[token] = id;
        id_to_token_[id] = token;

        added_tokens_.push_back({
            token,
            id,
            special,
            normalized
        });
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

void Tokenizer::init_pre_tokenizer(const std::string& model_dir) {
    std::string file_path = model_dir + "/tokenizer.json";

    std::ifstream file(file_path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Failed to open tokenizer.json: " + file_path
        );
    }

    nlohmann::json tokenizer;
    file >> tokenizer;

    // 读取 PreTokenizer 正则
    const auto& pattern_json =
        tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"];

    if (!pattern_json.contains("Regex")) {
        throw std::runtime_error(
            "PreTokenizer Regex pattern not found"
        );
    }

    std::string regex = pattern_json["Regex"].get<std::string>();

    // UTF-8 转 ICU UnicodeString
    icu::UnicodeString pattern_text =
        icu::UnicodeString::fromUTF8(regex);

    UErrorCode status = U_ZERO_ERROR;
    UParseError parse_error{};

    // 编译正则表达式
    pre_tokenizer_pattern_.reset(
        icu::RegexPattern::compile(
            pattern_text,
            0,
            parse_error,
            status
        )
    );

    if (U_FAILURE(status) || !pre_tokenizer_pattern_) {
        throw std::runtime_error(
            std::string("Failed to compile PreTokenizer regex: ") +
            u_errorName(status)
        );
    }
}

void Tokenizer::init_normalizer(const std::string& model_dir) {
    std::string file_path = model_dir + "/tokenizer.json";

    std::ifstream file(file_path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Failed to open tokenizer.json: " + file_path
        );
    }

    nlohmann::json tokenizer;
    file >> tokenizer;

    // 当前 tokenizer.json 中的 normalizer 配置
    const auto& normalizer = tokenizer["normalizer"];

    if (normalizer.is_null()) {
        use_nfc_normalizer_ = false;
        return;
    }

    std::string type = normalizer["type"].get<std::string>();

    if (type == "NFC") {
        use_nfc_normalizer_ = true;
    } else {
        throw std::runtime_error(
            "Unsupported normalizer type: " + type
        );
    }
}

size_t Tokenizer::get_vocab_size() const {
    return vocab_.size();
}

size_t Tokenizer::get_merge_count() const {
    return bpe_ranks_.size();
}

const std::vector<AddedToken>& Tokenizer::get_added_tokens() const {
    return added_tokens_;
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

std::string Tokenizer::normalize(const std::string& text) const {
    if (!use_nfc_normalizer_) {
        return text;
    }

    UErrorCode status = U_ZERO_ERROR;

    // 1. 获取 ICU NFC Normalizer
    const UNormalizer2* normalizer =
        unorm2_getNFCInstance(&status);

    if (U_FAILURE(status)) {
        throw std::runtime_error(
            std::string("Failed to get NFC normalizer: ") +
            u_errorName(status)
        );
    }

    // 2. UTF-8 转 ICU UnicodeString
    icu::UnicodeString input =
        icu::UnicodeString::fromUTF8(text);

    // 3. 转换为 UTF-16 数据
    std::vector<UChar> input_buffer(input.length() + 1);

    input.extract(
        0,
        input.length(),
        input_buffer.data()
    );

    // 4. 先计算规范化后的 UTF-16 长度
    status = U_ZERO_ERROR;

    int32_t output_length = unorm2_normalize(
        normalizer,
        input_buffer.data(),
        input.length(),
        nullptr,
        0,
        &status
    );

    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        throw std::runtime_error(
            std::string("Failed to calculate NFC output length: ") +
            u_errorName(status)
        );
    }

    // 5. 分配输出缓冲区
    status = U_ZERO_ERROR;

    std::vector<UChar> output_buffer(output_length + 1);

    // 6. 执行 NFC 规范化
    unorm2_normalize(
        normalizer,
        input_buffer.data(),
        input.length(),
        output_buffer.data(),
        output_length + 1,
        &status
    );

    if (U_FAILURE(status)) {
        throw std::runtime_error(
            std::string("NFC normalization failed: ") +
            u_errorName(status)
        );
    }

    // 7. UTF-16 转 UTF-8
    icu::UnicodeString output(
        output_buffer.data(),
        output_length
    );

    std::string result;
    output.toUTF8String(result);

    return result;
}

std::vector<std::string> Tokenizer::pre_tokenize(const std::string& text) const {
    std::vector<std::string> result;

    UErrorCode status = U_ZERO_ERROR;

    // UTF-8 转 ICU UnicodeString
    std::string normalized_text = normalize(text);

    icu::UnicodeString input =
        icu::UnicodeString::fromUTF8(normalized_text);

    // 创建匹配器
    std::unique_ptr<icu::RegexMatcher> matcher(
        pre_tokenizer_pattern_->matcher(input, status)
    );

    if (U_FAILURE(status) || !matcher) {
        throw std::runtime_error(
            std::string("Failed to create regex matcher: ") +
            u_errorName(status)
        );
    }

    // 查找所有匹配片段
    while (matcher->find(status)) {
        icu::UnicodeString matched = matcher->group(status);

        if (U_FAILURE(status)) {
            throw std::runtime_error(
                "Failed to get regex match"
            );
        }

        std::string part;
        matched.toUTF8String(part);

        result.push_back(std::move(part));
    }

    if (U_FAILURE(status)) {
        throw std::runtime_error(
            std::string("Regex matching failed: ") +
            u_errorName(status)
        );
    }

    return result;
}

static std::vector<std::string> split_utf8_chars(
    const std::string& text
) {
    std::vector<std::string> result;

    for (size_t i = 0; i < text.size();) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        size_t length = 1;

        if ((c & 0xE0) == 0xC0) {
            length = 2;
        } else if ((c & 0xF0) == 0xE0) {
            length = 3;
        } else if ((c & 0xF8) == 0xF0) {
            length = 4;
        }

        if (i + length > text.size()) {
            throw std::runtime_error("Invalid UTF-8 sequence");
        }

        result.push_back(text.substr(i, length));
        i += length;
    }

    return result;
}

std::vector<std::string> Tokenizer::encode_piece( const std::string& piece) const {
    // 1. ByteLevel 编码
    std::string encoded = byte_level_encode(piece);

    // 2. 拆分成 Unicode 字符
    std::vector<std::string> chars =
        split_utf8_chars(encoded);

    // 3. 执行 BPE 合并
    return apply_bpe(chars);
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> result;

    auto segments = split_added_tokens(text);

    for (const auto& segment : segments) {
        // Added Token 直接输出 ID
        if (segment.is_added_token()) {
            result.push_back(segment.added_token_id);
            continue;
        }

        // 普通文本走原来的编码流程
        auto pieces = pre_tokenize(segment.text);

        for (const auto& piece : pieces) {
            auto tokens = encode_piece(piece);

            for (const auto& token : tokens) {
                result.push_back(token_to_id(token));
            }
        }
    }

    return result;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
    std::string result;
    std::string normal_buffer;

    // 将普通 Token 缓冲区还原为原始文本
    auto flush_normal_buffer = [&]() {
        if (!normal_buffer.empty()) {
            result += byte_level_decode(normal_buffer);
            normal_buffer.clear();
        }
    };

    for (int id : ids) {
        std::string token = id_to_token(id);

        // 判断是否为 Added Token
        const AddedToken* added_token = nullptr;

        for (const auto& item : added_tokens_) {
            if (item.id == id) {
                added_token = &item;
                break;
            }
        }

        if (added_token != nullptr) {
            flush_normal_buffer();

            if (skip_special_tokens && added_token->special) {
                continue;
            }

            // Added Token 原样保留
            result += token;
        } else {
            // 普通 Token 暂存，等待统一 ByteLevel Decode
            normal_buffer += token;
        }
    }

    flush_normal_buffer();

    return result;
}

std::vector<Tokenizer::TokenizerSegment> Tokenizer::split_added_tokens(const std::string& text) const {
    std::vector<TokenizerSegment> result;

    size_t pos = 0;
    size_t normal_start = 0;

    while (pos < text.size()) {
        const AddedToken* matched = nullptr;

        // 查找当前位置匹配的最长 Added Token
        for (const auto& token : added_tokens_) {
            const std::string& content = token.content;

            if (content.empty() || pos + content.size() > text.size()) {
                continue;
            }

            if (text.compare(pos, content.size(), content) == 0) {
                if (matched == nullptr ||
                    content.size() > matched->content.size()) {
                    matched = &token;
                }
            }
        }

        if (matched == nullptr) {
            ++pos;
            continue;
        }

        // 保存 Added Token 前面的普通文本
        if (normal_start < pos) {
            result.push_back({
                text.substr(normal_start, pos - normal_start),
                -1
            });
        }

        // 保存 Added Token
        result.push_back({
            matched->content,
            matched->id
        });

        pos += matched->content.size();
        normal_start = pos;
    }

    // 保存最后剩余的普通文本
    if (normal_start < text.size()) {
        result.push_back({
            text.substr(normal_start),
            -1
        });
    }

    return result;
}

}