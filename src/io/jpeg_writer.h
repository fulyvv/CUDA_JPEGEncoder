#ifndef JPEG_WRITER_H
#define JPEG_WRITER_H

#include <cstdint>
#include <vector>
#include <string>

// Write a complete JPEG file from encoded bitstream
bool write_jpeg_file(const std::string& filepath,
                     int width, int height,
                     const uint8_t* bitstream, int bitstream_len,
                     const uint8_t* luma_quant,
                     const uint8_t* chroma_quant);

#endif
