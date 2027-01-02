#include "test_framework.hpp"
#include "test_utils.hpp"

#include <cppinfer/core/tensor.hpp>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace cppinfer::core;

// ---------------- dtype 辅助函数 ----------------

TEST(dtype_size_F32) {
    EXPECT_EQ(dtype_size(DType::F32), 4u);
}

TEST(dtype_size_F16) {
    EXPECT_EQ(dtype_size(DType::F16), 2u);
}

TEST(dtype_size_BF16) {
    EXPECT_EQ(dtype_size(DType::BF16), 2u);
}

TEST(bf16_roundtrip_exact) {
    // 这些值在 BF16 中可精确表示
    const float values[] = {
        0.0f, 1.0f, 2.0f, 3.0f, 0.5f, 0.25f, 0.125f,
        -1.0f, -2.0f, -0.5f, -3.0f
    };

    for (float v : values) {
        uint16_t bits = float_to_bf16(v);
        float back = bf16_to_float(bits);
        EXPECT_EQ(back, v);
    }
}

TEST(bf16_known_bits) {
    // 1.0 的 IEEE-754 f32 为 0x3F800000，取高 16 位
    EXPECT_EQ(float_to_bf16(1.0f), 0x3F80u);

    // 0.5 的 f32 为 0x3F000000
    EXPECT_EQ(float_to_bf16(0.5f), 0x3F00u);

    // 0 的 f32 为 0x00000000
    EXPECT_EQ(float_to_bf16(0.0f), 0x0000u);

    // -1.0 的 f32 为 0xBF800000，取高 16 位
    EXPECT_EQ(float_to_bf16(-1.0f), 0xBF80u);
}

TEST(bf16_to_float_known) {
    EXPECT_EQ(bf16_to_float(0x3F80u), 1.0f);
    EXPECT_EQ(bf16_to_float(0x3F00u), 0.5f);
    EXPECT_EQ(bf16_to_float(0x0000u), 0.0f);
    EXPECT_EQ(bf16_to_float(0xBF80u), -1.0f);
}

// ---------------- Tensor 构造 ----------------

TEST(tensor_construct_1d) {
    Tensor t({4}, DType::F32);
    EXPECT_EQ(t.get_numel(), 4u);
    EXPECT_EQ(t.get_data_size(), 16u);  // 4 * 4
    EXPECT_EQ(t.get_dtype(), DType::F32);

    auto shape = t.get_shape();
    EXPECT_EQ(shape.size(), 1u);
    EXPECT_EQ(shape[0], 4);

    auto strides = t.get_strides();
    EXPECT_EQ(strides.size(), 1u);
    EXPECT_EQ(strides[0], 1u);
}

TEST(tensor_construct_2d) {
    Tensor t({2, 3}, DType::F32);
    EXPECT_EQ(t.get_numel(), 6u);
    EXPECT_EQ(t.get_data_size(), 24u);  // 6 * 4

    auto shape = t.get_shape();
    EXPECT_EQ(shape.size(), 2u);
    EXPECT_EQ(shape[0], 2);
    EXPECT_EQ(shape[1], 3);

    auto strides = t.get_strides();
    EXPECT_EQ(strides.size(), 2u);
    EXPECT_EQ(strides[0], 3u);  // 2x3 行优先：行步长 3
    EXPECT_EQ(strides[1], 1u);
}

TEST(tensor_construct_3d) {
    Tensor t({2, 3, 4}, DType::BF16);
    EXPECT_EQ(t.get_numel(), 24u);
    EXPECT_EQ(t.get_data_size(), 48u);  // 24 * 2

    auto strides = t.get_strides();
    EXPECT_EQ(strides[0], 12u);  // 3*4
    EXPECT_EQ(strides[1], 4u);
    EXPECT_EQ(strides[2], 1u);
}

TEST(tensor_construct_default_dtype) {
    Tensor t({2, 2});  // 默认 F32
    EXPECT_EQ(t.get_dtype(), DType::F32);
}

TEST(tensor_data_ptr_not_null) {
    Tensor t({2, 2}, DType::F32);
    EXPECT_TRUE(t.data_ptr() != nullptr);
}

// ---------------- 非法维度 ----------------

TEST(tensor_invalid_dimension_zero) {
    EXPECT_THROW(Tensor({0, 3}, DType::F32), std::invalid_argument);
}

TEST(tensor_invalid_dimension_negative) {
    EXPECT_THROW(Tensor({-1, 3}, DType::F32), std::invalid_argument);
}

// ---------------- fill_ ----------------

TEST(tensor_fill_f32) {
    Tensor t({2, 3}, DType::F32);
    t.fill_(7.5f);

    float v = t[0][0];
    EXPECT_EQ(v, 7.5f);

    float v2 = t[1][2];
    EXPECT_EQ(v2, 7.5f);
}

TEST(tensor_fill_bf16) {
    Tensor t({2, 2}, DType::BF16);
    t.fill_(3.0f);

    float v = t[0][0];
    EXPECT_EQ(v, 3.0f);
}

TEST(tensor_fill_f16_not_implemented) {
    Tensor t({2, 2}, DType::F16);
    EXPECT_THROW(t.fill_(1.0f), std::runtime_error);
}

// ---------------- 索引读写 ----------------

TEST(tensor_indexing_write_read) {
    Tensor t({2, 3}, DType::F32);

    t[0][0] = 1.0f;
    t[0][1] = 2.0f;
    t[0][2] = 3.0f;
    t[1][0] = 4.0f;
    t[1][1] = 5.0f;
    t[1][2] = 6.0f;

    float v = t[1][2];
    EXPECT_EQ(v, 6.0f);

    // 修改后再读
    t[1][2] = 9.0f;
    float v2 = t[1][2];
    EXPECT_EQ(v2, 9.0f);
}

TEST(tensor_indexing_const_read) {
    Tensor t({2, 3}, DType::F32);
    t[0][1] = 42.0f;

    const Tensor& ct = t;
    float v = ct[0][1];
    EXPECT_EQ(v, 42.0f);
}

TEST(tensor_index_out_of_range) {
    Tensor t({2, 3}, DType::F32);

    // 第一维越界
    EXPECT_THROW(t[5], std::out_of_range);

    // 第二维越界（通过索引代理访问）
    bool thrown = false;
    try {
        float v = t[0][3];  // 3 >= shape[1]=3
        (void)v;
    } catch (const std::out_of_range&) {
        thrown = true;
    }
    EXPECT_TRUE(thrown);
}

TEST(tensor_scalar_index) {
    // 空 shape 视为标量，不能索引
    Tensor t({}, DType::F32);

    bool thrown = false;
    try {
        auto v = t[0];
        (void)v;
    } catch (const std::out_of_range&) {
        thrown = true;
    }
    EXPECT_TRUE(thrown);
}

TEST(tensor_f16_read_not_implemented) {
    Tensor t({2, 2}, DType::F16);

    bool thrown = false;
    try {
        float v = t[0][0];
        (void)v;
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    EXPECT_TRUE(thrown);
}