#pragma once

// 轻量级单元测试框架
// 用法：
//   TEST(名称) {
//       EXPECT_EQ(实际, 期望);
//       EXPECT_TRUE(表达式);
//   }

#include <string>
#include <vector>
#include <functional>
#include <iostream>
#include <sstream>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace test_framework {

struct TestCase {
    std::string name;
    std::function<void()> body;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& failure_count() {
    static int count = 0;
    return count;
}

inline std::string& current_test() {
    static std::string name;
    return name;
}

struct Registrar {
    Registrar(const std::string& name, std::function<void()> body) {
        registry().push_back({name, std::move(body)});
    }
};

template <typename T>
inline std::string to_str(const T& value) {
    std::ostringstream oss;
    if constexpr (std::is_enum_v<T>) {
        oss << static_cast<std::underlying_type_t<T>>(value);
    } else {
        oss << value;
    }
    return oss.str();
}

inline std::string to_str(bool value) {
    return value ? "true" : "false";
}

inline std::string to_str(const std::string& value) {
    return value;
}

inline std::string to_str(const char* value) {
    return std::string(value);
}

inline void report_failure(const std::string& expr, const std::string& detail) {
    ++failure_count();
    std::cerr << "  [FAIL] " << current_test() << ": " << expr << "\n         "
              << detail << "\n";
}

inline void report_pass() {
    // 通过时不打印；只统计失败
}

} // namespace test_framework

#define TEST(name)                                                     \
    static void test_##name();                                          \
    static ::test_framework::Registrar reg_##name(#name, test_##name);  \
    static void test_##name()

#define EXPECT_TRUE(expr)                                               \
    do {                                                                   \
        if (!(expr)) {                                                      \
            ::test_framework::report_failure(                               \
                "EXPECT_TRUE(" #expr ")", "expected true, got false");        \
        }                                                                      \
    } while (false)

#define EXPECT_FALSE(expr)                                               \
    do {                                                                   \
        if ((expr)) {                                                      \
            ::test_framework::report_failure(                               \
                "EXPECT_FALSE(" #expr ")", "expected false, got true");       \
        }                                                                      \
    } while (false)

#define EXPECT_EQ(a, b)                                                   \
    do {                                                                   \
        auto&& _a = (a);                                                     \
        auto&& _b = (b);                                                     \
        if (!(_a == _b)) {                                                   \
            ::test_framework::report_failure(                               \
                #a " == " #b,                                                \
                "got " + ::test_framework::to_str(_a) +                   \
                ", expected " + ::test_framework::to_str(_b));              \
        }                                                                      \
    } while (false)

#define EXPECT_NEAR(a, b, tol)                                            \
    do {                                                                   \
        auto&& _a = (a);                                                     \
        auto&& _b = (b);                                                     \
        auto _tol = (tol);                                                   \
        auto _diff = std::fabs(_a - _b);                                   \
        if (_diff > _tol) {                                                 \
            ::test_framework::report_failure(                               \
                #a " ~= " #b,                                                \
                "got " + ::test_framework::to_str(_a) +                   \
                ", expected " + ::test_framework::to_str(_b) +              \
                " (tolerance " + ::test_framework::to_str(_tol) + ")");    \
        }                                                                      \
    } while (false)

#define EXPECT_THROW(expr, ex_type)                                        \
    do {                                                                   \
        bool _thrown = false;                                                \
        try { (void)(expr); }                                              \
        catch (const ex_type&) { _thrown = true; }                          \
        catch (...) { _thrown = false; }                                    \
        if (!_thrown) {                                                      \
            ::test_framework::report_failure(                               \
                "EXPECT_THROW(" #expr ", " #ex_type ")",                    \
                "no " #ex_type " was thrown");                             \
        }                                                                      \
    } while (false)

#define EXPECT_NO_THROW(expr)                                               \
    do {                                                                   \
        bool _thrown = false;                                                \
        try { (void)(expr); }                                              \
        catch (...) { _thrown = true; }                                      \
        if (_thrown) {                                                      \
            ::test_framework::report_failure(                               \
                "EXPECT_NO_THROW(" #expr ")", "an exception was thrown");     \
        }                                                                      \
    } while (false)

namespace test_framework {

inline int run_all() {
    std::cout << "========================================\n";
    std::cout << "Running " << registry().size() << " tests...\n";
    std::cout << "========================================\n";

    int before = failure_count();

    for (auto& tc : registry()) {
        current_test() = tc.name;
        int before_test = failure_count();
        std::cout << "[ RUN      ] " << tc.name << "\n";
        try {
            tc.body();
        } catch (const std::exception& e) {
            std::cerr << "  [ERROR] unexpected exception: " << e.what() << "\n";
            ++failure_count();
        } catch (...) {
            std::cerr << "  [ERROR] unexpected non-std exception\n";
            ++failure_count();
        }

        int after_test = failure_count();
        if (after_test == before_test) {
            std::cout << "[       OK ] " << tc.name << "\n";
        }
    }

    int total_failed = failure_count() - before;
    std::cout << "========================================\n";
    std::cout << (total_failed == 0 ? "  [PASSED] " : "  [FAILED] ")
              << total_failed << " failure(s)\n";
    std::cout << "========================================\n";
    return total_failed == 0 ? 0 : 1;
}

} // namespace test_framework