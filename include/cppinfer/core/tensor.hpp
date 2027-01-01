#pragma once

#include<vector>

namespace cppinfer::core{

enum class DType {
    F32,   // 32-bit float，4 字节
    F16,   // 16-bit float，2 字节
    BF16   // Brain Float 16，2 字节
};

//返回对应数据类型占用的字节数
size_t dtype_size(DType dtype);

uint16_t float_to_bf16(float value);

float bf16_to_float(uint16_t value);

class Tensor
{
private:
    std::vector<uint8_t> data;
    std::vector<int> shape;
    size_t numel;
    std::vector<size_t> strides;
    DType dtype;

    // 传入数组计算访问一维数据的哪个元素
    size_t calculate_offset(const std::vector<size_t>& indices) const;


public:

    class IndexProxy {
    private:
        Tensor* tensor;
        std::vector<size_t> indices;
    public:
        IndexProxy(Tensor* tensor, std::vector<size_t> indices);
        IndexProxy operator[](size_t index);
        IndexProxy& operator=(float value);
        operator float() const; //类型转换运算符重载
    };

    class ConstIndexProxy {
    private:
        const Tensor* tensor;
        std::vector<size_t> indices;
    public:
        ConstIndexProxy(const Tensor* tensor, const std::vector<size_t> indices);
        ConstIndexProxy operator[](size_t index);
        operator float() const;
    };

public:

    Tensor(const std::vector<int>& shape, DType dtype = DType::F32);
    ~Tensor();

    // 获取元素总数
    size_t get_numel() const;

    // 获取 Tensor 形状
    const std::vector<int>& get_shape() const;

    // 获取 strides 
    const std::vector<size_t>& get_strides() const;

    // 获取数据类型
    DType get_dtype() const;

    // 获取数据占用的字节数
    size_t get_data_size() const;

    // 获取 data_ptr 
    void* data_ptr();
    const void* data_ptr() const;

    void fill_(float value);

    // 打印Tensor信息
    void print_info() const;

    IndexProxy operator[](size_t index);
    ConstIndexProxy operator[](size_t index) const;
};


}   //namespace cppinfer::core