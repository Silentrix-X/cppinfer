#include "cppinfer/core/tensor.hpp"
#include <vector>
#include <iostream>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace cppinfer::core {

size_t dtype_size(DType dtype){
    size_t res = 0;
    switch (dtype)
    {
    case DType::F32:
        res = 4;
        break;
    case DType::F16:
        res = 2;
        break;
    case DType::BF16:
        res = 2;
        break;
    default:
        throw std::invalid_argument("Unsupported DType");
    }
    return res;
}

uint16_t float_to_bf16(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));

    // NaN 特殊处理
    if ((bits & 0x7F800000) == 0x7F800000 &&
        (bits & 0x007FFFFF) != 0) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040);
    }

    // Round to Nearest Even
    uint32_t rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    bits += rounding_bias;

    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;

    float result;
    std::memcpy(&result, &bits, sizeof(result));

    return result;
}

Tensor::Tensor(const std::vector<int>& shape, DType dtype) 
    : shape(shape), numel(1) , dtype(dtype){

    strides.resize(shape.size(), 1);

    for(int i = static_cast<int>(shape.size()) - 1; i >= 0; i--){
        if(shape[i] <= 0){
            throw std::invalid_argument("Invalid tensor dimension");
        }

        strides[i] = static_cast<size_t>(numel);

        numel *= static_cast<size_t>(shape[i]);
    }

    size_t data_size = numel * dtype_size(dtype);
    data.resize(data_size, 0);
}

Tensor::~Tensor(){

}

size_t Tensor::get_numel() const{
    return numel;
}

const std::vector<int>& Tensor::get_shape() const{
    return shape;
}

const std::vector<size_t>& Tensor::get_strides() const{
    return strides;
}

DType Tensor::get_dtype() const {
    return dtype;
}

size_t Tensor::get_data_size() const {
    return data.size();
}

void* Tensor::data_ptr(){
    return data.data();
}
const void* Tensor::data_ptr() const{
    return data.data();
}

void Tensor::fill_(float value){
    switch (dtype) {
        case DType::F32: {
            for (size_t i = 0; i < numel; ++i) {
                std::memcpy(
                    data.data() + i * sizeof(float),
                    &value,
                    sizeof(float)
                );
            }
            break;
        }

        case DType::BF16: {
            uint16_t bf16_value = float_to_bf16(value);

            for (size_t i = 0; i < numel; ++i) {
                std::memcpy(
                    data.data() + i * sizeof(uint16_t),
                    &bf16_value,
                    sizeof(uint16_t)
                );
            }
            break;
        }

        case DType::F16:
            throw std::runtime_error("F16 fill is not implemented yet");

        default:
            throw std::invalid_argument("Unsupported DType");
    }
}

void Tensor::print_info() const{
    std::cout<< "Shape: ";

    for(int dim:shape){
        std::cout<<dim<<" ";
    }
    std::cout << "\nNumel: " << numel << std::endl;
    std::cout << "Data size: "<< data.size() << std::endl;
}

Tensor::IndexProxy Tensor::operator[](size_t index){
    if (shape.empty()) {
        throw std::out_of_range("Cannot index a scalar tensor");
    }

    if (index >= static_cast<size_t>(shape[0])) {
        throw std::out_of_range("Tensor index out of range");
    }
    return Tensor::IndexProxy(this, {index});
}

Tensor::ConstIndexProxy Tensor::operator[](size_t index) const{
    if (shape.empty()) {
        throw std::out_of_range("Cannot index a scalar tensor");
    }

    if (index >= static_cast<size_t>(shape[0])) {
        throw std::out_of_range("Tensor index out of range");
    }
    return Tensor::ConstIndexProxy(this, {index});
}

size_t Tensor::calculate_offset(const std::vector<size_t>& indices) const{
    if(indices.size() != shape.size()){
        throw std::invalid_argument("Incorrect number of indices");
    }

    size_t offset = 0;
    for(size_t i = 0; i < indices.size(); i++){
        offset += indices[i] * strides[i];
    }
    return offset;
}

Tensor::IndexProxy::IndexProxy(Tensor* tensor, std::vector<size_t> indices):
    tensor(tensor), indices(indices){
    
}

Tensor::IndexProxy Tensor::IndexProxy::operator[](size_t index){
    if(indices.size() >= tensor->shape.size()){
        throw std::invalid_argument("Too many indices");
    }

    if(index >= static_cast<size_t>(tensor->shape[indices.size()])){
        throw std::out_of_range("Tensor index out of range");
    } 

    std::vector<size_t> new_indices = indices;
    new_indices.push_back(index);

    return Tensor::IndexProxy(tensor, new_indices);
}

Tensor::IndexProxy& Tensor::IndexProxy::operator=(float value){
size_t offset = tensor->calculate_offset(indices);
    size_t byte_offset = offset * dtype_size(tensor->dtype);

    switch (tensor->dtype) {
        case DType::F32: {
            std::memcpy(
                tensor->data.data() + byte_offset,
                &value,
                sizeof(float)
            );
            break;
        }

        case DType::BF16: {
            uint16_t bf16_value = float_to_bf16(value);

            std::memcpy(
                tensor->data.data() + byte_offset,
                &bf16_value,
                sizeof(uint16_t)
            );
            break;
        }

        case DType::F16:
            throw std::runtime_error("F16 write is not implemented yet");

        default:
            throw std::invalid_argument("Unsupported DType");
    }

    return *this;
}

Tensor::IndexProxy::operator float() const {
    size_t offset = tensor->calculate_offset(indices);
    size_t byte_offset = offset * dtype_size(tensor->dtype);

    switch (tensor->dtype) {
        case DType::F32: {
            float value;
            std::memcpy(&value, tensor->data.data() + byte_offset, sizeof(float));
            return value;
        }

        case DType::BF16: {
            uint16_t value;
            std::memcpy(&value, tensor->data.data() + byte_offset, sizeof(uint16_t));
            return bf16_to_float(value);
        }

        case DType::F16:
            throw std::runtime_error("F16 read is not implemented yet");

        default:
            throw std::invalid_argument("Unsupported DType");
    }
}

Tensor::ConstIndexProxy::ConstIndexProxy(const Tensor* tensor,const std::vector<size_t> indices):
    tensor(tensor), indices(indices){
    
}

Tensor::ConstIndexProxy Tensor::ConstIndexProxy::operator[](size_t index){
    if(indices.size() >= tensor->shape.size()){
        throw std::invalid_argument("Too many indices");
    }

    if(index >= static_cast<size_t>(tensor->shape[indices.size()])){
        throw std::out_of_range("Tensor index out of range");
    } 

    std::vector<size_t> new_indices = indices;
    new_indices.push_back(index);

    return Tensor::ConstIndexProxy(tensor, new_indices);
}

Tensor::ConstIndexProxy::operator float() const{
    size_t offset = tensor->calculate_offset(indices);
    size_t byte_offset = offset * dtype_size(tensor->dtype);

    switch (tensor->dtype) {
        case DType::F32: {
            float value;
            std::memcpy(&value, tensor->data.data() + byte_offset, sizeof(float));
            return value;
        }

        case DType::BF16: {
            uint16_t value;
            std::memcpy(&value, tensor->data.data() + byte_offset, sizeof(uint16_t));
            return bf16_to_float(value);
        }

        case DType::F16:
            throw std::runtime_error("F16 read is not implemented yet");

        default:
            throw std::invalid_argument("Unsupported DType");
    }
}

}