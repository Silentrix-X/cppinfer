#include "test_framework.hpp"
#include "test_utils.hpp"

#include <cppinfer/common/log.hpp>

#include <string>

using namespace cppinfer::common;

TEST(log_level_name_info) {
    EXPECT_TRUE(std::string(level_name(LogLevel::Info)) == "INFO");
}

TEST(log_level_name_warn) {
    EXPECT_TRUE(std::string(level_name(LogLevel::Warn)) == "WARN");
}

TEST(log_level_name_error) {
    EXPECT_TRUE(std::string(level_name(LogLevel::Error)) == "ERROR");
}

TEST(log_level_name_unknown) {
    // 越界的枚举值返回 "UNKNOWN"
    LogLevel unknown = static_cast<LogLevel>(999);
    EXPECT_TRUE(std::string(level_name(unknown)) == "UNKNOWN");
}