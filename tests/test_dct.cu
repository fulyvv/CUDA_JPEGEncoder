#include "kernels/jpeg_encoder.cuh"
#include <cstdio>

int main() {
    // Test with a simple 8x8 block: all pixels = 16 (Y=16, after level shift = -112)
    uint8_t h_block[64];
    for (int i = 0; i < 64; i++) h_block[i] = 16;

    uint8_t* d_block;
    int16_t* d_out;
    uint8_t* d_quant;
    cudaMalloc(&d_block, 64);
    cudaMalloc(&d_out, 64 * sizeof(int16_t));
    cudaMalloc(&d_quant, 64);
    cudaMemcpy(d_block, h_block, 64, cudaMemcpyHostToDevice);
    cudaMemcpy(d_quant, h_luma_quant, 64, cudaMemcpyHostToDevice);

    dim3 block(8, 8);
    dim3 grid(1, 1);
    dct_quant_zigzag_kernel<<<grid, block>>>(d_block, d_out, 8, 8, d_quant);

    int16_t h_out[64];
    cudaMemcpy(h_out, d_out, 64 * sizeof(int16_t), cudaMemcpyDeviceToHost);

    printf("DCT+Quant output (zigzag order):\n");
    for (int i = 0; i < 64; i++) {
        printf("%4d ", h_out[i]);
        if ((i + 1) % 8 == 0) printf("\n");
    }

    // Expected: DC = round(-112 * 8 / 16) = -56, all AC = 0
    printf("Expected DC: -56, AC[1..63]: 0\n");

    cudaFree(d_block); cudaFree(d_out); cudaFree(d_quant);
    return 0;
}
