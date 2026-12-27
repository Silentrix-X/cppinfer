#pragma once

#include <cstdio>
#include <iostream>
#include <string_view>

namespace cppinfer::common {

enum class LogLevel {
    Info,
    Warn,
    Error,
};

inline const char* level_name(LogLevel level) {
    switch (level) {
        case LogLevel::Info:  return "INFO";
        case LogLevel::Warn:  return "WARN";
        case LogLevel::Error: return "ERROR";
    }
    return "UNKNOWN";
}

inline void log(LogLevel level, std::string_view msg) {
    std::ostream& os = (level == LogLevel::Error) ? std::cerr : std::cout;
    os << "[" << level_name(level) << "] " << msg << "\n";
}

inline void log_info(std::string_view msg) {
    log(LogLevel::Info, msg);
}

inline void log_warn(std::string_view msg) {
    log(LogLevel::Warn, msg);
}

inline void log_error(std::string_view msg) {
    log(LogLevel::Error, msg);
}

} // namespace cppinfer::common