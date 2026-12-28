#include "cppinfer/core/tensor.hpp"
#include <vector>
#include <iostream>

namespace cppinfer::core {

Tensor::Tensor(const std::vector<int>& shape) : shape(shape), numel(1){

    strides.resize(shape.size(), 1);

    for(int i = static_cast<int>(shape.size() - 1); i >= 0; i--){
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

const std::vector<int>& Tensor::get_strides() const{
    return strides;
}

void Tensor::print_info() const{
    std::cout<< "Shape: ";

    for(int dim:shape){
        std::cout<<dim<<" ";
    }
    std::cout << "\nNumel: " << numel << std::endl;
    std::cout << "Data size: "<< data.size() << std::endl;
}

float& Tensor::operator()(const std::vector<int>& indices){
    if(indices.size() != shape.size()){
        throw std::invalid_argument("Tensor dimension mismatch");
    }
    
    size_t offset = 0;

    for(size_t i = 0; i < indices.size(); i++){
        if(indices[i]<0 || indices[i]>=shape[i]){
            throw std::out_of_range("Tensor index out of range");
        }

        offset += static_cast<size_t>(indices[i]) * strides[i];
    }

    return data[offset];
}

const float& Tensor::operator()(const std::vector<int>& indices) const{
    if(indices.size() != shape.size()){
        throw std::invalid_argument("Tensor dimension mismatch");
    }
    
    size_t offset = 0;

    for(size_t i = 0; i < indices.size(); i++){
        if(indices[i]<0 || indices[i]>=shape[i]){
            throw std::out_of_range("Tensor index out of range");
        }

        offset += static_cast<size_t>(indices[i]) * strides[i];
    }

    return data[offset];
}



}