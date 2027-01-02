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

int main() {
    UErrorCode status = U_ZERO_ERROR;
    UParseError parse_error{};

    const char* regex =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    auto pattern = icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(regex),
        0,
        parse_error,
        status
    );

    if (U_FAILURE(status) || pattern == nullptr) {
        std::cerr << "Regex compile failed: "
                  << u_errorName(status) << '\n';
        return 1;
    }

    icu::UnicodeString input =
        icu::UnicodeString::fromUTF8("Hello world! 你好，世界！");

    auto matcher = pattern->matcher(input, status);

    if (U_FAILURE(status) || matcher == nullptr) {
        std::cerr << "Matcher creation failed: "
                  << u_errorName(status) << '\n';
        delete pattern;
        return 1;
    }

    int count = 0;

    while (matcher->find(status)) {
        int32_t start = matcher->start(status);
        int32_t end = matcher->end(status);

        icu::UnicodeString matched;

        matched = matcher->group(status);

        if (U_FAILURE(status)) {
            std::cerr << "Group failed: "
                      << u_errorName(status) << '\n';
            break;
        }

        std::string part;
        matched.toUTF8String(part);

        std::cout << "Match " << count++
                  << " [" << start << ", " << end << "] "
                  << "[" << part << "]"
                  << '\n';
    }

    if (U_FAILURE(status)) {
        std::cerr << "Regex matching failed: "
                  << u_errorName(status) << '\n';
    }

    delete matcher;
    delete pattern;

    return U_FAILURE(status) ? 1 : 0;
}
