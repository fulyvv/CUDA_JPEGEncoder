#ifndef JPEG_ENCODER_CUH
#define JPEG_ENCODER_CUH

#include <cuda_runtime.h>
#include <stdint.h>

#define CHECK(call)                                                            \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            printf("CUDA Error %s:%d %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(err));                                   \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// AAN DCT constants
#define C_a 1.387039845322148f
#define C_b 1.306562964876377f
#define C_c 1.175875602419359f
#define C_d 0.785694958387102f
#define C_e 0.541196100146197f
#define C_f 0.275899379282943f
#define C_norm 0.3535533905932737f

// Standard JPEG luminance quantization table
static const uint8_t h_luma_quant[64] = {
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
};

// Standard JPEG chrominance quantization table
static const uint8_t h_chroma_quant[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

// ZigZag scan order
static const uint8_t h_zigzag[64] = {
    0,  1,  5,  6,  14, 15, 27, 28,
    2,  4,  7,  13, 16, 26, 29, 42,
    3,  8,  12, 17, 25, 30, 41, 43,
    9,  11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
};

// Kernel declarations
__global__ void rgb_to_ycbcr_kernel(const uint8_t* bgr, uint8_t* y, uint8_t* cb, uint8_t* cr,
                                     int width, int height);

// mode: 0=4:2:0, 1=4:2:2, 2=4:4:4
__global__ void chroma_downsample_kernel(const uint8_t* cb_full, const uint8_t* cr_full,
                                          uint8_t* cb_ds, uint8_t* cr_ds,
                                          int full_w, int full_h, int mode);

// Combined DCT + Quantization + ZigZag kernel
// Input: uint8_t plane (with level shift -128 applied inside kernel)
// Output: int16_t zigzag[64] per block, contiguous
__global__ void dct_quant_zigzag_kernel(const uint8_t* plane, int16_t* out_zigzag,
                                        int width, int height,
                                        const uint8_t* quant_table);

// Compute DC differences in-place following MCU scan order
// y_blocks_per_mcu: 4 for 4:2:0, 2 for 4:2:2, 1 for 4:4:4
__global__ void compute_dc_diffs_kernel_y(int16_t* coeffs, int mcus_x, int mcus_y, int y_blocks_per_mcu);
__global__ void compute_dc_diffs_kernel_c(int16_t* coeffs, int mcus_x, int mcus_y);

// Parallel DC diff helpers: extract DC values in MCU scan order,
// run exclusive_scan, then write back differences
__global__ void extract_dc_y_kernel(const int16_t* coeffs, int16_t* dc_out,
                                    int mcus_x, int mcus_y, int y_blocks_per_mcu);
__global__ void write_dc_diff_y_kernel(int16_t* coeffs, const int16_t* dc_diffs,
                                       int mcus_x, int mcus_y, int y_blocks_per_mcu);
__global__ void extract_dc_c_kernel(const int16_t* coeffs, int16_t* dc_out, int num_blocks);
__global__ void write_dc_diff_c_kernel(int16_t* coeffs, const int16_t* dc_diffs, int num_blocks);

// Parallel adjacent difference: out[i] = in[i] - in[i-1] (out[0] = in[0])
__global__ void adjacent_diff_kernel(int16_t* out, const int16_t* in, int n);

// Device function for writing bits (declared in huffman_gpu.cu but usable here if needed)
// Keeping kernels separate for modularity

#endif
