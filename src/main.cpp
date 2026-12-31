#include <nlohmann/json.hpp>
#include <cppinfer/common/log.hpp>
#include <cppinfer/core/config.hpp>
#include <cppinfer/core/tensor.hpp>
#include<string>
#include<iostream>
using namespace std;

using json = nlohmann::json;

int main() {
    json j = {
        {"name", "test"},
        {"value", 123}
    };
    cout<< j.dump()<<endl;
    json j2 = json::parse(R"({"key":"hello"})");
    cout<<j2["key"]<<endl;
    cout<<"--------------"<<endl;

    cppinfer::core::Tensor t({2, 3});

    t[1][2] = 10.0f;  // 正常

    // t[2][0];          // 第一维越界
    // t[1][3];          // 第二维越界
    // t[1][2][0];       // 索引层数过多

    cppinfer::core::Tensor t1({2, 3});
    t1[0];  // 返回 IndexProxy

    const cppinfer::core::Tensor& ct = t1;
    ct[0]; // 返回 ConstIndexProxy

    ct.print_info();
    cout<<"--------------"<<endl;   

    cppinfer::common::log_info("hello cppinfer");
    cppinfer::common::log_warn("warn test");
    cppinfer::common::log_error("error test");

    using namespace cppinfer;


    try {
        core::ModelConfig cfg = core::load_model_config("./model/Qwen2.5-0.5B-Instruct");

        std::cout << "hidden_size: " << cfg.hidden_size << "\n";
        std::cout << "intermediate_size: " << cfg.intermediate_size << "\n";
        std::cout << "num_hidden_layers: " << cfg.num_hidden_layers << "\n";
        std::cout << "num_attention_heads: " << cfg.num_attention_heads << "\n";
        std::cout << "num_key_value_heads: " << cfg.num_key_value_heads << "\n";
        std::cout << "vocab_size: " << cfg.vocab_size << "\n";
        std::cout << "max_position_embeddings: " << cfg.max_position_embeddings << "\n";
        std::cout << "rms_norm_eps: " << cfg.rms_norm_eps << "\n";
        std::cout << "rope_theta: " << cfg.rope_theta << "\n";
        std::cout << "tie_word_embeddings: " << (cfg.tie_word_embeddings ? "true" : "false") << "\n";
        return 0;
    } catch (const std::exception& e) {
        common::log_error(std::string("failed to load config: ") + e.what());
        return 1;
    }
    return 0;
}
