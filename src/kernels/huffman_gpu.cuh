#ifndef HUFFMAN_GPU_CUH
#define HUFFMAN_GPU_CUH

#include <cuda_runtime.h>
#include <stdint.h>

// Maximum output bytes per MCU (4 Y blocks + 1 Cb + 1 Cr, worst case)
// Each 8x8 block worst case ~260 bytes after stuffing
#define MAX_MCU_OUTPUT_BYTES 2048

struct HuffmanCode {
    uint16_t code;      // huffman code word
    uint8_t  length;    // code length in bits
};

// Initialize huffman tables on host, copy to device constant memory
void init_huffman_tables();

// GPU Huffman encode kernel
// Each CUDA block processes one MCU
// Input: zigzag_coeffs arranged as [num_mcus][6][64] (6 blocks per MCU: Y0,Y1,Y2,Y3,Cb,Cr)
// Output: per-MCU byte buffers + sizes (in BITS)
// y_blocks_per_mcu: 4 for 4:2:0, 2 for 4:2:2, 1 for 4:4:4
__global__ void huffman_encode_mcu_kernel(
    const int16_t* y_coeffs,     // [num_y_blocks][64]
    const int16_t* cb_coeffs,    // [num_c_blocks][64]
    const int16_t* cr_coeffs,    // [num_c_blocks][64]
    int mcus_x, int mcus_y,
    uint8_t* mcu_outputs,        // [num_mcus][MAX_MCU_OUTPUT_BYTES]
    int* mcu_sizes,              // [num_mcus] in BITS
    int y_blocks_per_mcu
);

// GPU compact kernel: copy used bytes from per-MCU buffers to a continuous buffer
// mcu_sizes is in BITS; kernel internally computes used_bytes = (bits + 7) / 8
// mcu_offsets must be exclusive prefix sum of USED BYTES
__global__ void compact_mcu_kernel(
    const uint8_t* mcu_outputs,
    const int* mcu_sizes,
    const int* mcu_offsets,
    int num_mcus,
    uint8_t* out_buffer
);

#endif
