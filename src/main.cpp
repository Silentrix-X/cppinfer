#include <nlohmann/json.hpp>
#include <cppinfer/common/log.hpp>
#include <cppinfer/core/config.hpp>
#include <cppinfer/core/tensor.hpp>
#include <cppinfer/core/tokenizer.hpp>
#include <cppinfer/io/safetensors_reader.hpp>
#include<string>
#include<iostream>
#include <fstream>
using namespace std;
using namespace cppinfer::core;
using json = nlohmann::json;

int main() {

    const std::string model_dir = "./model/Qwen2.5-0.5B-Instruct";

    try {
        cppinfer::core::Tokenizer tokenizer("./model/Qwen2.5-0.5B-Instruct");

        std::cout << "===== Tokenizer Vocabulary =====\n";

        std::cout << "Vocab size: "
                  << tokenizer.get_vocab_size() << "\n";

        std::cout << "\n===== Token Lookup =====\n";

        std::cout << "9707 -> "
                  << tokenizer.id_to_token(9707) << "\n";

        std::cout << "Hello -> "
                  << tokenizer.token_to_id("Hello") << "\n";

        std::cout << "\n===== Special Token =====\n";

        std::cout << "<|im_end|> -> "
                  << tokenizer.token_to_id("<|im_end|>") << "\n";

            std::cout << "Merge count: "
          << tokenizer.get_merge_count() << "\n";


        std::string original = "Hello world!";

        std::string encoded = tokenizer.byte_level_encode(original);
        std::string decoded = tokenizer.byte_level_decode(encoded);

        std::cout << "Original: " << original << std::endl;
        std::cout << "Encoded: " << encoded << std::endl;
        std::cout << "Decoded: " << decoded << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
