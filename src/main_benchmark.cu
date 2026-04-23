#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <algorithm>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/reduce.h>

#include "io/bmp_reader.h"
#include "kernels/jpeg_encoder.cuh"
#include "kernels/huffman_gpu.cuh"
#include "io/jpeg_writer.h"

__global__ void compute_byte_sizes_kernel(const int* bit_sizes, int* byte_sizes, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    byte_sizes[idx] = (bit_sizes[idx] + 7) / 8;
}

void scale_quant_table(uint8_t* dst, const uint8_t* src, int quality) {
    float scale;
    if (quality < 50)
        scale = 50.0f / quality;
    else
        scale = 2.0f - quality / 50.0f;

    for (int i = 0; i < 64; i++) {
        int v = (int)roundf(src[i] * scale);
        if (v < 1) v = 1;
        if (v > 255) v = 255;
        dst[i] = (uint8_t)v;
    }
}

int main(int argc, char** argv) {
    const char* input_path = (argc > 1) ? argv[1] : "../bgr8.bmp";
    const char* output_path = (argc > 2) ? argv[2] : "output.jpg";
    int quality = (argc > 3) ? atoi(argv[3]) : 75;
    int num_runs = (argc > 4) ? atoi(argv[4]) : 30;
    if (quality < 1 || quality > 100) {
        fprintf(stderr, "Quality must be between 1 and 100\n");
        return 1;
    }
    int sampling_mode = 0; // 0=420
    if (argc > 5) {
        int mode = atoi(argv[5]);
        if (mode == 420 || mode == 422 || mode == 444) {
            sampling_mode = (mode == 444) ? 2 : (mode == 422) ? 1 : 0;
        }
    }
    printf("Sampling mode: %s\n", (sampling_mode == 2) ? "4:4:4" : (sampling_mode == 1) ? "4:2:2" : "4:2:0");
    printf("Benchmark: encoding %d times in a single process\n", num_runs);

    // Quant tables
    uint8_t luma_quant_natural[64];
    uint8_t chroma_quant_natural[64];
    scale_quant_table(luma_quant_natural, h_luma_quant, quality);
    scale_quant_table(chroma_quant_natural, h_chroma_quant, quality);
    uint8_t luma_quant_zz[64];
    uint8_t chroma_quant_zz[64];
    for (int i = 0; i < 64; i++) {
        luma_quant_zz[i] = luma_quant_natural[h_zigzag[i]];
        chroma_quant_zz[i] = chroma_quant_natural[h_zigzag[i]];
    }

    // Read BMP once
    BMPImage bmp;
    auto t_read_start = std::chrono::high_resolution_clock::now();
    if (!read_bmp(input_path, bmp)) {
        fprintf(stderr, "Failed to read BMP\n");
        return 1;
    }
    auto t_read_end = std::chrono::high_resolution_clock::now();
    auto read_ms = std::chrono::duration<float, std::milli>(t_read_end - t_read_start).count();
    printf("Read BMP: %.3f ms\n", read_ms);

    int orig_width = bmp.width;
    int orig_height = bmp.height;
    printf("Input: %dx%d BMP\n", orig_width, orig_height);

    // MCU size depends on sampling mode
    int mcu_w = (sampling_mode == 2) ? 8 : 16;
    int mcu_h = (sampling_mode == 1) ? 8 : (sampling_mode == 2) ? 8 : 16;
    int y_blocks_per_mcu = (sampling_mode == 2) ? 1 : (sampling_mode == 1) ? 2 : 4;

    // Pad dimensions to multiples of MCU size
    int padded_w = ((orig_width + mcu_w - 1) / mcu_w) * mcu_w;
    int padded_h = ((orig_height + mcu_h - 1) / mcu_h) * mcu_h;

    if (padded_w != orig_width || padded_h != orig_height) {
        printf("Padding to %dx%d\n", padded_w, padded_h);
        std::vector<uint8_t> padded_data(padded_w * padded_h * 3);
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < orig_height; y++) {
            memcpy(padded_data.data() + y * padded_w * 3,
                   bmp.bgr_data.data() + y * orig_width * 3,
                   orig_width * 3);
            for (int x = orig_width; x < padded_w; x++) {
                int src_idx = (y * orig_width + (orig_width - 1)) * 3;
                int dst_idx = (y * padded_w + x) * 3;
                padded_data[dst_idx]     = bmp.bgr_data[src_idx];
                padded_data[dst_idx + 1] = bmp.bgr_data[src_idx + 1];
                padded_data[dst_idx + 2] = bmp.bgr_data[src_idx + 2];
            }
        }
        #pragma omp parallel for schedule(static)
        for (int y = orig_height; y < padded_h; y++) {
            memcpy(padded_data.data() + y * padded_w * 3,
                   padded_data.data() + (orig_height - 1) * padded_w * 3,
                   padded_w * 3);
        }
        bmp.bgr_data = std::move(padded_data);
        bmp.width = padded_w;
        bmp.height = padded_h;
    }

    int width = bmp.width;
    int height = bmp.height;
    int mcus_x = width / mcu_w;
    int mcus_y = height / mcu_h;
    int num_mcus = mcus_x * mcus_y;
    int y_blocks_x = width / 8;
    int y_blocks_y = height / 8;
    int num_y_blocks = y_blocks_x * y_blocks_y;

    int c_blocks_x, c_blocks_y;
    if (sampling_mode == 2) {
        c_blocks_x = width / 8;
        c_blocks_y = height / 8;
    } else if (sampling_mode == 1) {
        c_blocks_x = width / 16;
        c_blocks_y = height / 8;
    } else {
        c_blocks_x = width / 16;
        c_blocks_y = height / 16;
    }
    int num_c_blocks = c_blocks_x * c_blocks_y;
    int chroma_full_size = width * height;

    // Allocate GPU memory once
    uint8_t *d_bgr, *d_y, *d_cb, *d_cr;
    uint8_t *d_cb_ds, *d_cr_ds;
    int16_t *d_y_zigzag, *d_cb_zigzag, *d_cr_zigzag;
    uint8_t* d_luma_quant;
    uint8_t* d_chroma_quant;

    CHECK(cudaMalloc(&d_bgr, width * height * 3));
    CHECK(cudaMalloc(&d_y, width * height));
    CHECK(cudaMalloc(&d_cb, chroma_full_size));
    CHECK(cudaMalloc(&d_cr, chroma_full_size));
    CHECK(cudaMalloc(&d_cb_ds, num_c_blocks * 64));
    CHECK(cudaMalloc(&d_cr_ds, num_c_blocks * 64));
    CHECK(cudaMalloc(&d_y_zigzag, num_y_blocks * 64 * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_cb_zigzag, num_c_blocks * 64 * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_cr_zigzag, num_c_blocks * 64 * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_luma_quant, 64));
    CHECK(cudaMalloc(&d_chroma_quant, 64));
    CHECK(cudaMemcpy(d_luma_quant, luma_quant_zz, 64, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_chroma_quant, chroma_quant_zz, 64, cudaMemcpyHostToDevice));

    // Grid/block configs
    dim3 block_rgb(16, 16);
    dim3 grid_rgb((width + 15) / 16, (height + 15) / 16);
    dim3 block_ds(16, 16);
    dim3 grid_ds;
    if (sampling_mode == 2) {
        grid_ds = dim3((width + 15) / 16, (height + 15) / 16);
    } else if (sampling_mode == 1) {
        grid_ds = dim3((width/2 + 15) / 16, (height + 15) / 16);
    } else {
        grid_ds = dim3((width/2 + 15) / 16, (height/2 + 15) / 16);
    }
    dim3 block_dct(8, 8);
    dim3 grid_y(y_blocks_x, y_blocks_y);
    dim3 grid_c(c_blocks_x, c_blocks_y);
    int c_dct_w = (sampling_mode == 2) ? width : (sampling_mode == 1) ? width / 2 : width / 2;
    int c_dct_h = (sampling_mode == 2) ? height : (sampling_mode == 1) ? height : height / 2;
    dim3 block_dc(256);
    dim3 grid_y_dc((num_y_blocks + 255) / 256);
    dim3 grid_c_dc((num_c_blocks + 255) / 256);
    dim3 grid_huff((num_mcus + 255) / 256);
    dim3 block_huff(256);

    // DC diff temp buffers (allocate once)
    int16_t *d_dc_y, *d_dc_y_diff, *d_dc_cb, *d_dc_cb_diff, *d_dc_cr, *d_dc_cr_diff;
    int num_y_total = num_mcus * y_blocks_per_mcu;
    CHECK(cudaMalloc(&d_dc_y, num_y_total * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_dc_y_diff, num_y_total * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_dc_cb, num_c_blocks * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_dc_cb_diff, num_c_blocks * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_dc_cr, num_c_blocks * sizeof(int16_t)));
    CHECK(cudaMalloc(&d_dc_cr_diff, num_c_blocks * sizeof(int16_t)));

    // Huffman buffers
    uint8_t* d_mcu_outputs;
    int* d_mcu_sizes;
    CHECK(cudaMalloc(&d_mcu_outputs, num_mcus * MAX_MCU_OUTPUT_BYTES));
    CHECK(cudaMalloc(&d_mcu_sizes, num_mcus * sizeof(int)));
    int* d_bit_offsets;
    CHECK(cudaMalloc(&d_bit_offsets, num_mcus * sizeof(int)));

    init_huffman_tables(); // once

    std::vector<float> run_times;
    run_times.reserve(num_runs);

    for (int run = 0; run < num_runs; run++) {
        auto run_start = std::chrono::high_resolution_clock::now();

        // H->D
        CHECK(cudaMemcpy(d_bgr, bmp.bgr_data.data(), width * height * 3, cudaMemcpyHostToDevice));

        // RGB->YCbCr
        rgb_to_ycbcr_kernel<<<grid_rgb, block_rgb>>>(d_bgr, d_y, d_cb, d_cr, width, height);

        // Chroma downsample
        chroma_downsample_kernel<<<grid_ds, block_ds>>>(d_cb, d_cr, d_cb_ds, d_cr_ds, width, height, sampling_mode);

        // DCT+Quant+ZZ
        dct_quant_zigzag_kernel<<<grid_y, block_dct>>>(d_y, d_y_zigzag, width, height, d_luma_quant);
        dct_quant_zigzag_kernel<<<grid_c, block_dct>>>(d_cb_ds, d_cb_zigzag, c_dct_w, c_dct_h, d_chroma_quant);
        dct_quant_zigzag_kernel<<<grid_c, block_dct>>>(d_cr_ds, d_cr_zigzag, c_dct_w, c_dct_h, d_chroma_quant);

        // DC diffs
        extract_dc_y_kernel<<<grid_y_dc, block_dc>>>(d_y_zigzag, d_dc_y, mcus_x, mcus_y, y_blocks_per_mcu);
        adjacent_diff_kernel<<<grid_y_dc, block_dc>>>(d_dc_y_diff, d_dc_y, num_y_total);
        write_dc_diff_y_kernel<<<grid_y_dc, block_dc>>>(d_y_zigzag, d_dc_y_diff, mcus_x, mcus_y, y_blocks_per_mcu);
        extract_dc_c_kernel<<<grid_c_dc, block_dc>>>(d_cb_zigzag, d_dc_cb, num_c_blocks);
        adjacent_diff_kernel<<<grid_c_dc, block_dc>>>(d_dc_cb_diff, d_dc_cb, num_c_blocks);
        write_dc_diff_c_kernel<<<grid_c_dc, block_dc>>>(d_cb_zigzag, d_dc_cb_diff, num_c_blocks);
        extract_dc_c_kernel<<<grid_c_dc, block_dc>>>(d_cr_zigzag, d_dc_cr, num_c_blocks);
        adjacent_diff_kernel<<<grid_c_dc, block_dc>>>(d_dc_cr_diff, d_dc_cr, num_c_blocks);
        write_dc_diff_c_kernel<<<grid_c_dc, block_dc>>>(d_cr_zigzag, d_dc_cr_diff, num_c_blocks);

        // Huffman encode
        CHECK(cudaMemset(d_mcu_outputs, 0, num_mcus * MAX_MCU_OUTPUT_BYTES));
        CHECK(cudaMemset(d_mcu_sizes, 0, num_mcus * sizeof(int)));
        huffman_encode_mcu_kernel<<<grid_huff, block_huff>>>(
            d_y_zigzag, d_cb_zigzag, d_cr_zigzag,
            mcus_x, mcus_y, d_mcu_outputs, d_mcu_sizes, y_blocks_per_mcu);

        // Bit compaction + stuffing
        thrust::device_ptr<int> bit_sizes_ptr(d_mcu_sizes);
        thrust::device_ptr<int> bit_offsets_ptr(d_bit_offsets);
        thrust::exclusive_scan(bit_sizes_ptr, bit_sizes_ptr + num_mcus, bit_offsets_ptr);
        int total_bits = thrust::reduce(bit_sizes_ptr, bit_sizes_ptr + num_mcus);
        int num_full_bytes = (total_bits + 7) / 8;

        uint8_t* d_bitstream = nullptr;
        uint8_t* d_stuffed = nullptr;
        CHECK(cudaMalloc(&d_bitstream, num_full_bytes));
        CHECK(cudaMemset(d_bitstream, 0, num_full_bytes));

        gpu_bit_compaction_kernel<<<grid_huff, block_huff>>>(
            d_mcu_outputs, d_mcu_sizes, d_bit_offsets, num_mcus, d_bitstream);
        if (total_bits % 8 != 0) {
            align_last_byte_kernel<<<1, 1>>>(d_bitstream, total_bits);
        }

        int* d_needs_stuff;
        int* d_stuffed_offsets;
        CHECK(cudaMalloc(&d_needs_stuff, num_full_bytes * sizeof(int)));
        CHECK(cudaMalloc(&d_stuffed_offsets, num_full_bytes * sizeof(int)));

        dim3 block_stuff(256);
        dim3 grid_stuff((num_full_bytes + 255) / 256);
        compute_stuffing_map_kernel<<<grid_stuff, block_stuff>>>(d_bitstream, num_full_bytes, d_needs_stuff);

        thrust::device_ptr<int> needs_ptr(d_needs_stuff);
        thrust::device_ptr<int> stuffed_off_ptr(d_stuffed_offsets);
        thrust::exclusive_scan(needs_ptr, needs_ptr + num_full_bytes, stuffed_off_ptr);
        int num_stuffs = thrust::reduce(needs_ptr, needs_ptr + num_full_bytes);
        int total_stuffed_bytes = num_full_bytes + num_stuffs;

        CHECK(cudaMalloc(&d_stuffed, total_stuffed_bytes));
        gpu_stuffing_kernel<<<grid_stuff, block_stuff>>>(
            d_bitstream, d_needs_stuff, d_stuffed_offsets, num_full_bytes, d_stuffed);

        // D->H
        uint8_t* h_stuffed_pinned;
        CHECK(cudaMallocHost(&h_stuffed_pinned, total_stuffed_bytes));
        CHECK(cudaMemcpy(h_stuffed_pinned, d_stuffed, total_stuffed_bytes, cudaMemcpyDeviceToHost));

        cudaFree(d_bitstream);
        cudaFree(d_needs_stuff);
        cudaFree(d_stuffed_offsets);
        cudaFree(d_stuffed);

        // File write
        if (!write_jpeg_file(output_path, orig_width, orig_height,
                             h_stuffed_pinned, total_stuffed_bytes,
                             luma_quant_zz, chroma_quant_zz, sampling_mode)) {
            fprintf(stderr, "Failed to write JPEG\n");
            return 1;
        }
        cudaFreeHost(h_stuffed_pinned);

        auto run_end = std::chrono::high_resolution_clock::now();
        auto run_ms = std::chrono::duration<float, std::milli>(run_end - run_start).count();
        run_times.push_back(run_ms);
    }

    // Cleanup
    cudaFree(d_bgr); cudaFree(d_y); cudaFree(d_cb); cudaFree(d_cr);
    cudaFree(d_cb_ds); cudaFree(d_cr_ds);
    cudaFree(d_y_zigzag); cudaFree(d_cb_zigzag); cudaFree(d_cr_zigzag);
    cudaFree(d_luma_quant); cudaFree(d_chroma_quant);
    cudaFree(d_mcu_outputs); cudaFree(d_mcu_sizes); cudaFree(d_bit_offsets);
    cudaFree(d_dc_y); cudaFree(d_dc_y_diff);
    cudaFree(d_dc_cb); cudaFree(d_dc_cb_diff);
    cudaFree(d_dc_cr); cudaFree(d_dc_cr_diff);

    // Statistics
    float min_time = *std::min_element(run_times.begin(), run_times.end());
    float max_time = *std::max_element(run_times.begin(), run_times.end());
    float avg_time = 0;
    for (float t : run_times) avg_time += t;
    avg_time /= num_runs;

    // Exclude first run (warmup) for more accurate average
    float avg_after_warmup = 0;
    for (int i = 1; i < num_runs; i++) avg_after_warmup += run_times[i];
    avg_after_warmup /= (num_runs - 1);

    printf("\n=== Benchmark Results (%d runs) ===\n", num_runs);
    printf("Run 1 (warmup): %.3f ms\n", run_times[0]);
    printf("Min: %.3f ms\n", min_time);
    printf("Max: %.3f ms\n", max_time);
    printf("Avg (all): %.3f ms\n", avg_time);
    printf("Avg (excl warmup): %.3f ms\n", avg_after_warmup);

    return 0;
}
