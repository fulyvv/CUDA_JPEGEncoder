#include "bmp_reader.h"
#include <cstdio>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

bool read_bmp(const std::string& filepath, BMPImage& out) {
    // Open file in binary mode, seek to end to get size
    FILE* fp = fopen(filepath.c_str(), "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open BMP: %s\n", filepath.c_str());
        return false;
    }

    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    // Read entire file into memory in one go
    std::vector<uint8_t> file_data(file_size);
    if (fread(file_data.data(), 1, file_size, fp) != (size_t)file_size) {
        fprintf(stderr, "Failed to read BMP data\n");
        fclose(fp);
        return false;
    }
    fclose(fp);

    const uint8_t* data = file_data.data();

    const BMP_FILEHEADER* fh = reinterpret_cast<const BMP_FILEHEADER*>(data);
    if (fh->bfType != 0x4D42) {
        fprintf(stderr, "Not a BMP file\n");
        return false;
    }

    const BMP_INFOHEADER* ih = reinterpret_cast<const BMP_INFOHEADER*>(data + sizeof(BMP_FILEHEADER));
    if (ih->biBitCount != 24 || ih->biCompression != 0) {
        fprintf(stderr, "Only 24-bit uncompressed BMP supported\n");
        return false;
    }

    out.width = ih->biWidth;
    out.height = (ih->biHeight < 0) ? -ih->biHeight : ih->biHeight;
    bool top_down = (ih->biHeight < 0);

    int row_bytes = out.width * 3;
    int padded_row = ((row_bytes + 3) >> 2) << 2;
    int padding = padded_row - row_bytes;

    out.bgr_data.resize(out.width * out.height * 3);

    const uint8_t* src = data + fh->bfOffBits;

    // Parallel row copy with vertical flip handling
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < out.height; ++row) {
        int dst_row_idx = top_down ? row : (out.height - 1 - row);
        const uint8_t* src_row = src + row * padded_row;
        uint8_t* dst_row = out.bgr_data.data() + dst_row_idx * row_bytes;
        memcpy(dst_row, src_row, row_bytes);
    }

    return true;
}
