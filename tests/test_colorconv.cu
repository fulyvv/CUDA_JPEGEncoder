#include "kernels/jpeg_encoder.cuh"
#include "io/bmp_reader.h"
#include <cstdio>

int main() {
    BMPImage bmp;
    if (!read_bmp("../bgr8.bmp", bmp)) {
        printf("Failed to read BMP\n");
        return 1;
    }
    int w = bmp.width, h = bmp.height;
    printf("BMP: %dx%d\n", w, h);

    uint8_t *d_bgr, *d_y, *d_cb, *d_cr;
    cudaMalloc(&d_bgr, w*h*3);
    cudaMalloc(&d_y, w*h);
    cudaMalloc(&d_cb, w*h);
    cudaMalloc(&d_cr, w*h);

    cudaMemcpy(d_bgr, bmp.bgr_data.data(), w*h*3, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((w+15)/16, (h+15)/16);
    rgb_to_ycbcr_kernel<<<grid, block>>>(d_bgr, d_y, d_cb, d_cr, w, h);

    std::vector<uint8_t> h_y(w*h), h_cb(w*h), h_cr(w*h);
    cudaMemcpy(h_y.data(), d_y, w*h, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cb.data(), d_cb, w*h, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cr.data(), d_cr, w*h, cudaMemcpyDeviceToHost);

    double sum_y=0, sum_cb=0, sum_cr=0;
    for (int i=0; i<w*h; i++) {
        sum_y += h_y[i];
        sum_cb += h_cb[i];
        sum_cr += h_cr[i];
    }
    printf("GPU Y/Cb/Cr mean: %.2f, %.2f, %.2f\n",
           sum_y/(w*h), sum_cb/(w*h), sum_cr/(w*h));

    // Reference calculation
    double ry=0, rcb=0, rcr=0;
    for (int i=0; i<w*h; i++) {
        uint8_t B = bmp.bgr_data[i*3];
        uint8_t G = bmp.bgr_data[i*3+1];
        uint8_t R = bmp.bgr_data[i*3+2];
        ry  += 0.299*R + 0.587*G + 0.114*B;
        rcb += -0.168736*R - 0.331264*G + 0.5*B + 128;
        rcr += 0.5*R - 0.418688*G - 0.081312*B + 128;
    }
    printf("CPU Y/Cb/Cr mean: %.2f, %.2f, %.2f\n",
           ry/(w*h), rcb/(w*h), rcr/(w*h));

    cudaFree(d_bgr); cudaFree(d_y); cudaFree(d_cb); cudaFree(d_cr);
    return 0;
}
