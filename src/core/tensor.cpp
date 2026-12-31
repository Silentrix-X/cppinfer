#include "cppinfer/core/tensor.hpp"
#include <vector>
#include <iostream>
#include <algorithm>

namespace cppinfer::core {

Tensor::Tensor(const std::vector<int>& shape) : shape(shape), numel(1){

    strides.resize(shape.size(), 1);

    for(int i = static_cast<int>(shape.size()) - 1; i >= 0; i--){
        if(shape[i] <= 0){
            throw std::invalid_argument("Invalid tensor dimension");
        }

        strides[i] = static_cast<size_t>(numel);

        numel *= static_cast<size_t>(shape[i]);
    }
    
    data.resize(numel,0.0f);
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

float* Tensor::data_ptr(){
    return data.data();
}
const float* Tensor::data_ptr() const{
    return data.data();
}

void Tensor::fill_(float value){
    std::fill(data.begin(), data.end(), value);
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
    if (index >= static_cast<size_t>(shape[0])) {
        throw std::out_of_range("Tensor index out of range");
    }
    return Tensor::IndexProxy(this, {index});
}

Tensor::ConstIndexProxy Tensor::operator[](size_t index) const{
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

Tensor::IndexProxy::~IndexProxy(){
    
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
    if(indices.size() != tensor->shape.size()){
        throw std::invalid_argument("Incomplete tensor indexing");
    }

    size_t offset = tensor->calculate_offset(indices);
    tensor->data[offset] = value;

    return *this;
}

Tensor::IndexProxy::operator float&() {
    if(indices.size() != tensor->shape.size()){
        throw std::invalid_argument("Incomplete tensor indexing");
    }

    size_t offset = tensor->calculate_offset(indices);
    return tensor->data[offset];
}

Tensor::ConstIndexProxy::ConstIndexProxy(const Tensor* tensor,const std::vector<size_t> indices):
    tensor(tensor), indices(indices){
    
}

Tensor::ConstIndexProxy::~ConstIndexProxy(){
    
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

Tensor::ConstIndexProxy::operator const float&() const{
    if(indices.size() != tensor->shape.size()){
        throw std::invalid_argument("Incomplete tensor indexing");
    }

    size_t offset = tensor->calculate_offset(indices);
    return tensor->data[offset];
}

}