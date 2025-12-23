#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>

inline std::vector<float> read_f32(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open: " + path);
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!f) throw std::runtime_error("Failed to read expected bytes from: " + path);
    return v;
}

inline int read_i32_1(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open: " + path);
    int v = 0;
    f.read(reinterpret_cast<char*>(&v), sizeof(int));
    if (!f) throw std::runtime_error("Failed to read int32 from: " + path);
    return v;
}