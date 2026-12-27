#include <nlohmann/json.hpp>
#include <cppinfer/common/log.hpp>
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

    cppinfer::common::log_info("hello cppinfer");
    cppinfer::common::log_warn("warn test");
    cppinfer::common::log_error("error test");
    return 0;
}
