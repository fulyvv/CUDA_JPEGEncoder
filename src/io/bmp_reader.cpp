#include "bmp_reader.h"
#include <fstream>
#include <iostream>

bool read_bmp(const std::string& filepath, BMPImage& out) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open BMP: " << filepath << std::endl;
        return false;
    }

    BMP_FILEHEADER fh;
    BMP_INFOHEADER ih;

    file.read(reinterpret_cast<char*>(&fh), sizeof(fh));
    if (fh.bfType != 0x4D42) {
        std::cerr << "Not a BMP file" << std::endl;
        return false;
    }

    file.read(reinterpret_cast<char*>(&ih), sizeof(ih));
    if (ih.biBitCount != 24 || ih.biCompression != 0) {
        std::cerr << "Only 24-bit uncompressed BMP supported" << std::endl;
        return false;
    }

    out.width = ih.biWidth;
    out.height = (ih.biHeight < 0) ? -ih.biHeight : ih.biHeight;

    int row_bytes = out.width * 3;
    int padded_row = ((row_bytes + 3) >> 2) << 2;
    int padding = padded_row - row_bytes;

    out.bgr_data.resize(out.width * out.height * 3);

    file.seekg(fh.bfOffBits, std::ios::beg);

    for (int row = 0; row < out.height; ++row) {
        int dst_row = (ih.biHeight < 0) ? row : (out.height - 1 - row);
        uint8_t* dst = out.bgr_data.data() + dst_row * out.width * 3;
        file.read(reinterpret_cast<char*>(dst), row_bytes);
        if (padding > 0) {
            file.seekg(padding, std::ios::cur);
        }
    }

    return true;
}
