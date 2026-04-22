#include "jpeg_encoder.cuh"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__constant__ uint8_t c_zigzag[64] = {
    0,  1,  5,  6,  14, 15, 27, 28,
    2,  4,  7,  13, 16, 26, 29, 42,
    3,  8,  12, 17, 25, 30, 41, 43,
    9,  11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
};

__device__ inline uint8_t clamp_u8(float v) {
    v = fmaxf(0.0f, fminf(255.0f, v));
    return (uint8_t)v;
}

// RGB->YCbCr (BMP stores BGR)
__global__ void rgb_to_ycbcr_kernel(const uint8_t* bgr, uint8_t* y, uint8_t* cb, uint8_t* cr,
                                     int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y_idx >= height) return;

    int idx = y_idx * width + x;
    int bgr_idx = idx * 3;
    uint8_t B = bgr[bgr_idx];
    uint8_t G = bgr[bgr_idx + 1];
    uint8_t R = bgr[bgr_idx + 2];

    y[idx]  = clamp_u8(0.299f * R + 0.587f * G + 0.114f * B);
    cb[idx] = clamp_u8(-0.168736f * R - 0.331264f * G + 0.5f * B + 128.0f);
    cr[idx] = clamp_u8(0.5f * R - 0.418688f * G - 0.081312f * B + 128.0f);
}

// Chroma downsampling: mode 0=4:2:0, 1=4:2:2, 2=4:4:4
__global__ void chroma_downsample_kernel(const uint8_t* cb_full, const uint8_t* cr_full,
                                          uint8_t* cb_ds, uint8_t* cr_ds,
                                          int full_w, int full_h, int mode) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (mode == 2) { // 4:4:4 - direct copy
        if (x >= full_w || y >= full_h) return;
        int idx = y * full_w + x;
        cb_ds[idx] = cb_full[idx];
        cr_ds[idx] = cr_full[idx];
    } else if (mode == 1) { // 4:2:2 - horizontal 2:1 average
        int half_w = full_w / 2;
        int half_h = full_h;
        if (x >= half_w || y >= half_h) return;
        int src_x = x * 2;
        int src_idx = y * full_w + src_x;
        int dst_idx = y * half_w + x;
        cb_ds[dst_idx] = (cb_full[src_idx] + cb_full[src_idx + 1]) / 2;
        cr_ds[dst_idx] = (cr_full[src_idx] + cr_full[src_idx + 1]) / 2;
    } else { // 4:2:0 - 2x2 average
        int half_w = full_w / 2;
        int half_h = full_h / 2;
        if (x >= half_w || y >= half_h) return;
        int src_x = x * 2;
        int src_y = y * 2;
        int src_idx = src_y * full_w + src_x;
        int dst_idx = y * half_w + x;
        cb_ds[dst_idx] = (cb_full[src_idx] + cb_full[src_idx + 1] +
                          cb_full[src_idx + full_w] + cb_full[src_idx + full_w + 1]) / 4;
        cr_ds[dst_idx] = (cr_full[src_idx] + cr_full[src_idx + 1] +
                          cr_full[src_idx + full_w] + cr_full[src_idx + full_w + 1]) / 4;
    }
}

// AAN DCT vector operation (8 elements)
__device__ void dct_vector(float* v0, int step) {
    float* v1 = v0 + step;
    float* v2 = v1 + step;
    float* v3 = v2 + step;
    float* v4 = v3 + step;
    float* v5 = v4 + step;
    float* v6 = v5 + step;
    float* v7 = v6 + step;

    float X07P = *v0 + *v7;
    float X16P = *v1 + *v6;
    float X25P = *v2 + *v5;
    float X34P = *v3 + *v4;

    float X07M = *v0 - *v7;
    float X61M = *v6 - *v1;
    float X25M = *v2 - *v5;
    float X43M = *v4 - *v3;

    float X07P34PP = X07P + X34P;
    float X07P34PM = X07P - X34P;
    float X16P25PP = X16P + X25P;
    float X16P25PM = X16P - X25P;

    *v0 = C_norm * (X07P34PP + X16P25PP);
    *v2 = C_norm * (C_b * X07P34PM + C_e * X16P25PM);
    *v4 = C_norm * (X07P34PP - X16P25PP);
    *v6 = C_norm * (C_e * X07P34PM - C_b * X16P25PM);

    *v1 = C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M);
    *v3 = C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M);
    *v5 = C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M);
    *v7 = C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M);
}

// Combined DCT + Quantization + ZigZag
// Block: (8, 8), Grid: (width/8, height/8)
// Each block processes one 8x8 pixel block
__global__ void dct_quant_zigzag_kernel(const uint8_t* plane, int16_t* out_zigzag,
                                        int width, int height,
                                        const uint8_t* quant_table) {
    cg::thread_block cta = cg::this_thread_block();
    __shared__ float s_mem[8 * 8];  // row-major 8x8

    int block_x = blockIdx.x;
    int block_y = blockIdx.y;
    int tx = threadIdx.x;  // 0-7
    int ty = threadIdx.y;  // 0-7

    // Global pixel coordinates
    int px = block_x * 8 + tx;
    int py = block_y * 8 + ty;

    // Load from global memory to shared memory, apply level shift (-128)
    float val = 0.0f;
    if (px < width && py < height) {
        val = (float)plane[py * width + px] - 128.0f;
    }
    s_mem[ty * 8 + tx] = val;
    cg::sync(cta);

    // Row-wise DCT: only 8 threads (ty==0, tx=0..7) process the 8 rows
    if (ty == 0) {
        float* row_ptr = s_mem + tx * 8;
        dct_vector(row_ptr, 1);
    }
    cg::sync(cta);

    // Column-wise DCT: only 8 threads (tx==0, ty=0..7) process the 8 columns
    if (tx == 0) {
        float* col_ptr = s_mem + ty;
        dct_vector(col_ptr, 8);
    }
    cg::sync(cta);

    // Quantization + ZigZag output
    float dct_val = s_mem[ty * 8 + tx];
    int zigzag_idx = c_zigzag[ty * 8 + tx];
    uint8_t q = quant_table[zigzag_idx];

    int16_t quant_val = (int16_t)roundf(dct_val / (float)q);

    // Output layout: each block outputs 64 int16_t contiguously
    int block_idx = block_y * (width / 8) + block_x;
    out_zigzag[block_idx * 64 + zigzag_idx] = quant_val;
}

// Compute DC differences in-place following MCU scan order
// Y: variable blocks per MCU, scanned left-to-right, top-to-bottom within MCU,
//    MCUs scanned left-to-right, top-to-bottom
__global__ void compute_dc_diffs_kernel_y(int16_t* coeffs, int mcus_x, int mcus_y, int y_blocks_per_mcu) {
    int16_t last_dc = 0;
    int y_blocks_per_row = mcus_x * ((y_blocks_per_mcu == 1) ? 1 : 2);
    for (int mcu_y = 0; mcu_y < mcus_y; mcu_y++) {
        for (int mcu_x = 0; mcu_x < mcus_x; mcu_x++) {
            for (int yb = 0; yb < y_blocks_per_mcu; yb++) {
                int bx, by;
                if (y_blocks_per_mcu == 1) {         // 4:4:4
                    bx = mcu_x;
                    by = mcu_y;
                } else if (y_blocks_per_mcu == 2) {  // 4:2:2
                    bx = mcu_x * 2 + yb;
                    by = mcu_y;
                } else {                             // 4:2:0
                    bx = mcu_x * 2 + (yb & 1);
                    by = mcu_y * 2 + (yb >> 1);
                }
                int block_idx = by * y_blocks_per_row + bx;
                int16_t dc = coeffs[block_idx * 64];
                coeffs[block_idx * 64] = dc - last_dc;
                last_dc = dc;
            }
        }
    }
}

// Cb/Cr: 1 block per MCU, scanned left-to-right, top-to-bottom
__global__ void compute_dc_diffs_kernel_c(int16_t* coeffs, int mcus_x, int mcus_y) {
    int16_t last_dc = 0;
    for (int mcu_y = 0; mcu_y < mcus_y; mcu_y++) {
        for (int mcu_x = 0; mcu_x < mcus_x; mcu_x++) {
            int block_idx = mcu_y * mcus_x + mcu_x;
            int16_t dc = coeffs[block_idx * 64];
            coeffs[block_idx * 64] = dc - last_dc;
            last_dc = dc;
        }
    }
}

// ------------------------------------------------------------------
// Parallel DC diff helpers
// ------------------------------------------------------------------

__global__ void extract_dc_y_kernel(const int16_t* coeffs, int16_t* dc_out,
                                    int mcus_x, int mcus_y, int y_blocks_per_mcu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = mcus_x * mcus_y * y_blocks_per_mcu;
    if (idx >= total) return;

    int y_blocks_per_row = mcus_x * ((y_blocks_per_mcu == 1) ? 1 : 2);
    int mcu_y = idx / (mcus_x * y_blocks_per_mcu);
    int rem = idx % (mcus_x * y_blocks_per_mcu);
    int mcu_x = rem / y_blocks_per_mcu;
    int yb = rem % y_blocks_per_mcu;

    int bx, by;
    if (y_blocks_per_mcu == 1) {         // 4:4:4
        bx = mcu_x;
        by = mcu_y;
    } else if (y_blocks_per_mcu == 2) {  // 4:2:2
        bx = mcu_x * 2 + yb;
        by = mcu_y;
    } else {                             // 4:2:0
        bx = mcu_x * 2 + (yb & 1);
        by = mcu_y * 2 + (yb >> 1);
    }
    int block_idx = by * y_blocks_per_row + bx;
    dc_out[idx] = coeffs[block_idx * 64];
}

__global__ void write_dc_diff_y_kernel(int16_t* coeffs, const int16_t* dc_diffs,
                                       int mcus_x, int mcus_y, int y_blocks_per_mcu) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = mcus_x * mcus_y * y_blocks_per_mcu;
    if (idx >= total) return;

    int y_blocks_per_row = mcus_x * ((y_blocks_per_mcu == 1) ? 1 : 2);
    int mcu_y = idx / (mcus_x * y_blocks_per_mcu);
    int rem = idx % (mcus_x * y_blocks_per_mcu);
    int mcu_x = rem / y_blocks_per_mcu;
    int yb = rem % y_blocks_per_mcu;

    int bx, by;
    if (y_blocks_per_mcu == 1) {         // 4:4:4
        bx = mcu_x;
        by = mcu_y;
    } else if (y_blocks_per_mcu == 2) {  // 4:2:2
        bx = mcu_x * 2 + yb;
        by = mcu_y;
    } else {                             // 4:2:0
        bx = mcu_x * 2 + (yb & 1);
        by = mcu_y * 2 + (yb >> 1);
    }
    int block_idx = by * y_blocks_per_row + bx;
    coeffs[block_idx * 64] = dc_diffs[idx];
}

__global__ void extract_dc_c_kernel(const int16_t* coeffs, int16_t* dc_out, int num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;
    dc_out[idx] = coeffs[idx * 64];
}

__global__ void write_dc_diff_c_kernel(int16_t* coeffs, const int16_t* dc_diffs, int num_blocks) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;
    coeffs[idx * 64] = dc_diffs[idx];
}

__global__ void adjacent_diff_kernel(int16_t* out, const int16_t* in, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    if (idx == 0)
        out[0] = in[0];
    else
        out[idx] = in[idx] - in[idx - 1];
}
