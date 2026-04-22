#include "kernels/huffman_gpu.cuh"
#include "kernels/jpeg_encoder.cuh"
#include <cstdio>

// Simple test: one MCU with known coefficients
int main() {
    init_huffman_tables();

    // Create 1 MCU: 4 Y blocks + 1 Cb + 1 Cr
    // Each block: 64 int16_t in zigzag order
    // Y block 0: DC=-56, AC all 0 (uniform Y=16)
    // Y blocks 1-3: same
    // Cb block: DC=0, AC all 0 (uniform Cb=128)
    // Cr block: same

    int num_mcus = 1;
    int num_y_blocks = 4;
    int num_c_blocks = 1;

    int16_t* d_y = nullptr;
    int16_t* d_cb = nullptr;
    int16_t* d_cr = nullptr;
    cudaMalloc(&d_y, num_y_blocks * 64 * sizeof(int16_t));
    cudaMalloc(&d_cb, num_c_blocks * 64 * sizeof(int16_t));
    cudaMalloc(&d_cr, num_c_blocks * 64 * sizeof(int16_t));

    int16_t h_y[4*64] = {0};
    int16_t h_cb[64] = {0};
    int16_t h_cr[64] = {0};
    for (int i = 0; i < 4; i++) h_y[i*64] = -56;

    cudaMemcpy(d_y, h_y, 4*64*sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cb, h_cb, 64*sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cr, h_cr, 64*sizeof(int16_t), cudaMemcpyHostToDevice);

    uint8_t* d_mcu_outputs;
    int* d_mcu_sizes;
    cudaMalloc(&d_mcu_outputs, num_mcus * MAX_MCU_OUTPUT_BYTES);
    cudaMalloc(&d_mcu_sizes, num_mcus * sizeof(int));
    cudaMemset(d_mcu_outputs, 0, num_mcus * MAX_MCU_OUTPUT_BYTES);
    cudaMemset(d_mcu_sizes, 0, num_mcus * sizeof(int));

    dim3 grid(1, 1);
    dim3 block(1, 1);
    huffman_encode_mcu_kernel<<<grid, block>>>(d_y, d_cb, d_cr, 1, 1, d_mcu_outputs, d_mcu_sizes);

    int h_size;
    uint8_t h_out[MAX_MCU_OUTPUT_BYTES];
    cudaMemcpy(&h_size, d_mcu_sizes, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out, d_mcu_outputs, MAX_MCU_OUTPUT_BYTES, cudaMemcpyDeviceToHost);

    printf("MCU output size: %d bits (%d bytes)\n", h_size, (h_size + 7) / 8);
    printf("Bytes: ");
    for (int i = 0; i < (h_size + 7) / 8; i++) {
        printf("%02X ", h_out[i]);
    }
    printf("\n");

    // Expected for 4 Y blocks (DC=-56 diff) + Cb + Cr:
    // Each Y block: DC cat(6)=? bits + VLI(-56,6)=6 bits + EOB=4 bits
    // Need to compute exact expected bytes

    cudaFree(d_y); cudaFree(d_cb); cudaFree(d_cr);
    cudaFree(d_mcu_outputs); cudaFree(d_mcu_sizes);
    return 0;
}
