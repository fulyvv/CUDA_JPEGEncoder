#ifndef BMP_READER_H
#define BMP_READER_H

#include <cstdint>
#include <vector>
#include <string>

#pragma pack(push, 2)
typedef struct {
    uint16_t bfType;
    uint32_t bfSize;
    uint16_t bfReserved1;
    uint16_t bfReserved2;
    uint32_t bfOffBits;
} BMP_FILEHEADER;

typedef struct {
    uint32_t biSize;
    int32_t  biWidth;
    int32_t  biHeight;
    uint16_t biPlanes;
    uint16_t biBitCount;
    uint32_t biCompression;
    uint32_t biSizeImage;
    int32_t  biXPelsPerMeter;
    int32_t  biYPelsPerMeter;
    uint32_t biClrUsed;
    uint32_t biClrImportant;
} BMP_INFOHEADER;
#pragma pack(pop)

struct BMPImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> bgr_data;
};

bool read_bmp(const std::string& filepath, BMPImage& out);

#endif
