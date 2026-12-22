#pragma once

#include <string>

namespace engine {

enum class ErrorCode : int {
    OK = 0,
    INVALID_ARGUMENT = 1,
    MISALIGNED_ADDR = 2,
    OOM_DEVICE = 3,
    NUMERICAL_NAN = 4,
    VERIFY_MISMATCH = 5,
    UNSUPPORTED_OP = 6,
    BACKEND_RUNTIME = 7,
};

struct Status {
    ErrorCode code = ErrorCode::OK;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::OK; }
    static Status Ok() { return Status{ErrorCode::OK, ""}; }
    static Status Error(ErrorCode c, std::string msg) { return Status{c, std::move(msg)}; }
};

#define ENGINE_TRY(expr)               \
    do {                               \
        engine::Status _st = (expr);   \
        if (!_st.ok()) return _st;     \
    } while (0)

}  // namespace engine
