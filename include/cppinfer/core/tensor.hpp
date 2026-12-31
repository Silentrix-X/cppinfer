#include<vector>


namespace cppinfer::core{

class Tensor
{
private:
    std::vector<float> data;
    std::vector<int> shape;
    size_t numel;
    std::vector<size_t> strides;

    // 传入数组计算访问一维数据的哪个元素
    size_t calculate_offset(const std::vector<size_t>& indices) const;
public:

    class IndexProxy {
    private:
        Tensor* tensor;
        std::vector<size_t> indices;
    public:
        IndexProxy(Tensor* tensor, std::vector<size_t> indices);
        ~IndexProxy();
        IndexProxy operator[](size_t index);
        IndexProxy& operator=(float value);
        operator float&(); //类型转换运算符重载
    };

    class ConstIndexProxy {
    private:
        const Tensor* tensor;
        std::vector<size_t> indices;
    public:
        ConstIndexProxy(const Tensor* tensor, const std::vector<size_t> indices);
        ~ConstIndexProxy();
        ConstIndexProxy operator[](size_t index);
        operator const float&() const;
    };

public:

    Tensor(const std::vector<int>& shape);
    ~Tensor();

    // 获取元素总数
    size_t get_numel() const;

    // 获取 Tensor 形状
    const std::vector<int>& get_shape() const;

    // 获取 strides 
    const std::vector<size_t>& get_strides() const;

    // 获取 data_ptr 
    float* data_ptr();
    const float* data_ptr() const;

    void fill_(float value);

    // 打印Tensor信息
    void print_info() const;

    IndexProxy operator[](size_t index);
    ConstIndexProxy operator[](size_t index) const;
};


}   //namespace cppinfer::core