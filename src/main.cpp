#include <nlohmann/json.hpp>
#include <cppinfer/common/log.hpp>
#include <cppinfer/core/config.hpp>
#include <cppinfer/core/tensor.hpp>
#include<string>
#include<iostream>
using namespace std;
using namespace cppinfer::core;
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

     // 1. 测试 F32
    Tensor a({2, 3});
    a.fill_(1.5f);

    std::cout << "===== F32 =====\n";
    a.print_info();
    std::cout << "a[0][0] = " << static_cast<float>(a[0][0]) << '\n';

    // 2. 测试 BF16
    Tensor b({2, 3}, DType::BF16);
    b.fill_(1.5f);

    std::cout << "\n===== BF16 =====\n";
    b.print_info();
    std::cout << "b[0][0] = " << static_cast<float>(b[0][0]) << '\n';

    // 3. 测试元素读写
    b[0][1] = 2.5f;
    std::cout << "b[0][1] = " << static_cast<float>(b[0][1]) << '\n';

    // 4. 测试 const 读取
    const Tensor& cb = b;
    std::cout << "const b[0][1] = " << static_cast<float>(cb[0][1]) << '\n';

    // 5. 测试越界访问
    std::cout << "\n===== Out of range =====\n";
    try {
        std::cout << static_cast<float>(b[2][0]) << '\n';
    } catch (const std::exception& e) {
        std::cout << "Caught exception: " << e.what() << '\n';
    }

    // 6. 测试 F16 暂未实现
    std::cout << "\n===== F16 =====\n";
    try {
        Tensor c({2, 3}, DType::F16);
        c.fill_(1.0f);
    } catch (const std::exception& e) {
        std::cout << "Caught exception: " << e.what() << '\n';
    }
    cout<<"\n--------------"<<endl;   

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
