#include<vector>


namespace cppinfer::core{

class Tensor
{
private:
    std::vector<float> data;
    std::vector<int> shape;
    size_t numel;
    std::vector<int> strides;

public:
    Tensor(const std::vector<int>& shape);
    ~Tensor();

    // 获取元素总数
    size_t get_numel() const;

    // 获取 Tensor 形状
    const std::vector<int>& get_shape() const;

    // 获取 strides 
    const std::vector<int>& get_strides() const;

    // 打印Tensor信息
    void print_info() const;

    // 重载() 支持t({1,2})这种方式获取元素
    float& operator()(const std::vector<int>& indices);
    const float& operator()(const std::vector<int>& indices) const;

};


}   //namespace cppinfer::core