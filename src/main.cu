#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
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
    if (quality < 1 || quality > 100) {
        fprintf(stderr, "Quality must be between 1 and 100\n");
        return 1;
    }
    // Parse sampling mode: 420, 422, 444
    int sampling_mode = 0; // 0=420, 1=422, 2=444
    if (argc > 4) {
        int mode = atoi(argv[4]);
        if (mode == 420 || mode == 422 || mode == 444) {
            sampling_mode = (mode == 444) ? 2 : (mode == 422) ? 1 : 0;
        }
    }
    printf("Sampling mode: %s\n", (sampling_mode == 2) ? "4:4:4" : (sampling_mode == 1) ? "4:2:2" : "4:2:0");

    // Scale quant tables by quality factor, then reorder from natural to zigzag order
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

    // ------------------------------------------------------------------
    // Timing helpers
    // ------------------------------------------------------------------
    auto time_gpu = [&](const char* name, auto&& lambda) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        lambda();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        printf("[TIMER] %s: %.3f ms\n", name, ms);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    };

    auto time_cpu = [&](const char* name, auto&& lambda) {
        auto t1 = std::chrono::high_resolution_clock::now();
        lambda();
        auto t2 = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration<float, std::milli>(t2 - t1).count();
        printf("[TIMER] %s: %.3f ms\n", name, ms);
    };

    auto total_start = std::chrono::high_resolution_clock::now();

    // ------------------------------------------------------------------
    // 1. Read BMP
    // ------------------------------------------------------------------
    BMPImage bmp;
    time_cpu("Read BMP", [&]() {
        if (!read_bmp(input_path, bmp)) {
            fprintf(stderr, "Failed to read BMP\n");
            exit(1);
        }
    });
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
            // Copy existing row
            memcpy(padded_data.data() + y * padded_w * 3,
                   bmp.bgr_data.data() + y * orig_width * 3,
                   orig_width * 3);
            // Right padding: replicate last pixel
            for (int x = orig_width; x < padded_w; x++) {
                int src_idx = (y * orig_width + (orig_width - 1)) * 3;
                int dst_idx = (y * padded_w + x) * 3;
                padded_data[dst_idx]     = bmp.bgr_data[src_idx];
                padded_data[dst_idx + 1] = bmp.bgr_data[src_idx + 1];
                padded_data[dst_idx + 2] = bmp.bgr_data[src_idx + 2];
            }
        }
        // Bottom padding: replicate last row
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

    // Chroma block dimensions depend on sampling mode
    int c_blocks_x, c_blocks_y;
    if (sampling_mode == 2) {        // 4:4:4
        c_blocks_x = width / 8;
        c_blocks_y = height / 8;
    } else if (sampling_mode == 1) { // 4:2:2
        c_blocks_x = width / 16;
        c_blocks_y = height / 8;
    } else {                         // 4:2:0
        c_blocks_x = width / 16;
        c_blocks_y = height / 16;
    }
    int num_c_blocks = c_blocks_x * c_blocks_y;

    // ------------------------------------------------------------------
    // 2. Allocate GPU memory
    // ------------------------------------------------------------------
    uint8_t *d_bgr, *d_y, *d_cb, *d_cr;
    uint8_t *d_cb_ds, *d_cr_ds;
    int16_t *d_y_zigzag, *d_cb_zigzag, *d_cr_zigzag;

    // For 4:4:4, chroma planes are same size as luma (no downsampling)
    int chroma_full_size = (sampling_mode == 2) ? width * height : width * height;
    uint8_t* d_luma_quant = nullptr;
    uint8_t* d_chroma_quant = nullptr;
    time_cpu("GPU memory allocation", [&]() {
        CHECK(cudaMalloc(&d_bgr, width * height * 3));
        CHECK(cudaMalloc(&d_y, width * height));
        CHECK(cudaMalloc(&d_cb, chroma_full_size));
        CHECK(cudaMalloc(&d_cr, chroma_full_size));
        CHECK(cudaMalloc(&d_cb_ds, num_c_blocks * 64));
        CHECK(cudaMalloc(&d_cr_ds, num_c_blocks * 64));
        CHECK(cudaMalloc(&d_y_zigzag, num_y_blocks * 64 * sizeof(int16_t)));
        CHECK(cudaMalloc(&d_cb_zigzag, num_c_blocks * 64 * sizeof(int16_t)));
        CHECK(cudaMalloc(&d_cr_zigzag, num_c_blocks * 64 * sizeof(int16_t)));

        // Quantization tables in device constant memory
        CHECK(cudaMalloc(&d_luma_quant, 64));
        CHECK(cudaMalloc(&d_chroma_quant, 64));
        CHECK(cudaMemcpy(d_luma_quant, luma_quant_zz, 64, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_chroma_quant, chroma_quant_zz, 64, cudaMemcpyHostToDevice));
    });

    // ------------------------------------------------------------------
    // 3. Copy BGR to GPU and convert to YCbCr
    // ------------------------------------------------------------------
    time_gpu("cudaMemcpy H->D", [&]() {
        CHECK(cudaMemcpy(d_bgr, bmp.bgr_data.data(), width * height * 3, cudaMemcpyHostToDevice));
    });

    dim3 block_rgb(16, 16);
    dim3 grid_rgb((width + 15) / 16, (height + 15) / 16);
    time_gpu("RGB->YCbCr", [&]() {
        rgb_to_ycbcr_kernel<<<grid_rgb, block_rgb>>>(d_bgr, d_y, d_cb, d_cr, width, height);
        CHECK(cudaGetLastError());
    });

    // ------------------------------------------------------------------
    // 4. Chroma downsampling
    // ------------------------------------------------------------------
    dim3 block_ds(16, 16);
    dim3 grid_ds;
    if (sampling_mode == 2) {        // 4:4:4
        grid_ds = dim3((width + 15) / 16, (height + 15) / 16);
    } else if (sampling_mode == 1) { // 4:2:2
        grid_ds = dim3((width/2 + 15) / 16, (height + 15) / 16);
    } else {                         // 4:2:0
        grid_ds = dim3((width/2 + 15) / 16, (height/2 + 15) / 16);
    }
    time_gpu("Chroma downsample", [&]() {
        chroma_downsample_kernel<<<grid_ds, block_ds>>>(d_cb, d_cr, d_cb_ds, d_cr_ds, width, height, sampling_mode);
        CHECK(cudaGetLastError());
    });

    // ------------------------------------------------------------------
    // 5. DCT + Quantization + ZigZag for Y, Cb, Cr
    // ------------------------------------------------------------------
    dim3 block_dct(8, 8);
    dim3 grid_y(y_blocks_x, y_blocks_y);
    dim3 grid_c(c_blocks_x, c_blocks_y);

    time_gpu("DCT+Quant+ZigZag (Y)", [&]() {
        dct_quant_zigzag_kernel<<<grid_y, block_dct>>>(d_y, d_y_zigzag, width, height, d_luma_quant);
        CHECK(cudaGetLastError());
    });

    int c_dct_w, c_dct_h;
    if (sampling_mode == 2) {        // 4:4:4
        c_dct_w = width; c_dct_h = height;
    } else if (sampling_mode == 1) { // 4:2:2
        c_dct_w = width / 2; c_dct_h = height;
    } else {                         // 4:2:0
        c_dct_w = width / 2; c_dct_h = height / 2;
    }

    time_gpu("DCT+Quant+ZigZag (Cb)", [&]() {
        dct_quant_zigzag_kernel<<<grid_c, block_dct>>>(d_cb_ds, d_cb_zigzag, c_dct_w, c_dct_h, d_chroma_quant);
        CHECK(cudaGetLastError());
    });

    time_gpu("DCT+Quant+ZigZag (Cr)", [&]() {
        dct_quant_zigzag_kernel<<<grid_c, block_dct>>>(d_cr_ds, d_cr_zigzag, c_dct_w, c_dct_h, d_chroma_quant);
        CHECK(cudaGetLastError());
    });

    // ------------------------------------------------------------------
    // 5.5 Compute DC differences in-place (parallel via extract + scan + writeback)
    // ------------------------------------------------------------------
    time_gpu("DC differences", [&]() {
        dim3 block_dc(256);

        // Y: extract DC in MCU scan order → adjacent diff (out-of-place) → writeback
        int num_y_total = num_mcus * y_blocks_per_mcu;
        int16_t *d_dc_y, *d_dc_y_diff;
        CHECK(cudaMalloc(&d_dc_y, num_y_total * sizeof(int16_t)));
        CHECK(cudaMalloc(&d_dc_y_diff, num_y_total * sizeof(int16_t)));
        dim3 grid_y((num_y_total + 255) / 256);
        extract_dc_y_kernel<<<grid_y, block_dc>>>(d_y_zigzag, d_dc_y, mcus_x, mcus_y, y_blocks_per_mcu);
        adjacent_diff_kernel<<<grid_y, block_dc>>>(d_dc_y_diff, d_dc_y, num_y_total);
        write_dc_diff_y_kernel<<<grid_y, block_dc>>>(d_y_zigzag, d_dc_y_diff, mcus_x, mcus_y, y_blocks_per_mcu);
        cudaFree(d_dc_y); cudaFree(d_dc_y_diff);

        // Cb
        int16_t *d_dc_cb, *d_dc_cb_diff;
        CHECK(cudaMalloc(&d_dc_cb, num_c_blocks * sizeof(int16_t)));
        CHECK(cudaMalloc(&d_dc_cb_diff, num_c_blocks * sizeof(int16_t)));
        dim3 grid_c((num_c_blocks + 255) / 256);
        extract_dc_c_kernel<<<grid_c, block_dc>>>(d_cb_zigzag, d_dc_cb, num_c_blocks);
        adjacent_diff_kernel<<<grid_c, block_dc>>>(d_dc_cb_diff, d_dc_cb, num_c_blocks);
        write_dc_diff_c_kernel<<<grid_c, block_dc>>>(d_cb_zigzag, d_dc_cb_diff, num_c_blocks);
        cudaFree(d_dc_cb); cudaFree(d_dc_cb_diff);

        // Cr
        int16_t *d_dc_cr, *d_dc_cr_diff;
        CHECK(cudaMalloc(&d_dc_cr, num_c_blocks * sizeof(int16_t)));
        CHECK(cudaMalloc(&d_dc_cr_diff, num_c_blocks * sizeof(int16_t)));
        extract_dc_c_kernel<<<grid_c, block_dc>>>(d_cr_zigzag, d_dc_cr, num_c_blocks);
        adjacent_diff_kernel<<<grid_c, block_dc>>>(d_dc_cr_diff, d_dc_cr, num_c_blocks);
        write_dc_diff_c_kernel<<<grid_c, block_dc>>>(d_cr_zigzag, d_dc_cr_diff, num_c_blocks);
        cudaFree(d_dc_cr); cudaFree(d_dc_cr_diff);

        CHECK(cudaGetLastError());
    });

    // ------------------------------------------------------------------
    // 6. Initialize Huffman tables on GPU
    // ------------------------------------------------------------------
    time_cpu("Init Huffman tables", [&]() {
        init_huffman_tables();
    });

    // ------------------------------------------------------------------
    // 7. GPU Huffman Encode (per MCU)
    // ------------------------------------------------------------------
    uint8_t* d_mcu_outputs;
    int* d_mcu_sizes;
    CHECK(cudaMalloc(&d_mcu_outputs, num_mcus * MAX_MCU_OUTPUT_BYTES));
    CHECK(cudaMalloc(&d_mcu_sizes, num_mcus * sizeof(int)));
    CHECK(cudaMemset(d_mcu_outputs, 0, num_mcus * MAX_MCU_OUTPUT_BYTES));
    CHECK(cudaMemset(d_mcu_sizes, 0, num_mcus * sizeof(int)));

    dim3 grid_huff((num_mcus + 255) / 256);
    dim3 block_huff(256);
    time_gpu("Huffman encode", [&]() {
        huffman_encode_mcu_kernel<<<grid_huff, block_huff>>>(
            d_y_zigzag, d_cb_zigzag, d_cr_zigzag,
            mcus_x, mcus_y,
            d_mcu_outputs, d_mcu_sizes,
            y_blocks_per_mcu);
        CHECK(cudaGetLastError());
    });

    // ------------------------------------------------------------------
    // 8. GPU bit compaction + GPU 0xFF stuffing + D->H
    // ------------------------------------------------------------------
    // Compute bit offsets (exclusive scan of bit sizes in BITS)
    int* d_bit_offsets;
    CHECK(cudaMalloc(&d_bit_offsets, num_mcus * sizeof(int)));
    thrust::device_ptr<int> bit_sizes_ptr(d_mcu_sizes);
    thrust::device_ptr<int> bit_offsets_ptr(d_bit_offsets);
    thrust::exclusive_scan(bit_sizes_ptr, bit_sizes_ptr + num_mcus, bit_offsets_ptr);
    int total_bits = thrust::reduce(bit_sizes_ptr, bit_sizes_ptr + num_mcus);
    int num_full_bytes = (total_bits + 7) / 8;

    printf("Total entropy coded bits: %d (%.1f KB)\n", total_bits, total_bits / 8.0 / 1024.0);

    uint8_t* d_bitstream = nullptr;
    uint8_t* d_stuffed = nullptr;
    uint8_t* h_stuffed_pinned = nullptr;
    int total_stuffed_bytes = 0;

    time_gpu("GPU bit compaction + stuffing", [&]() {
        dim3 block_bc(256);
        dim3 grid_bc((num_mcus + 255) / 256);

        // Allocate and zero bitstream buffer
        CHECK(cudaMalloc(&d_bitstream, num_full_bytes));
        CHECK(cudaMemset(d_bitstream, 0, num_full_bytes));

        // GPU bit compaction: merge per-MCU bits into continuous bitstream
        gpu_bit_compaction_kernel<<<grid_bc, block_bc>>>(
            d_mcu_outputs, d_mcu_sizes, d_bit_offsets, num_mcus, d_bitstream);
        CHECK(cudaGetLastError());

        // Byte alignment: fill remaining bits with 1s
        if (total_bits % 8 != 0) {
            align_last_byte_kernel<<<1, 1>>>(d_bitstream, total_bits);
        }

        // 0xFF stuffing: compute map, scan, then write
        int* d_needs_stuff;
        int* d_stuffed_offsets;
        CHECK(cudaMalloc(&d_needs_stuff, num_full_bytes * sizeof(int)));
        CHECK(cudaMalloc(&d_stuffed_offsets, num_full_bytes * sizeof(int)));

        dim3 block_stuff(256);
        dim3 grid_stuff((num_full_bytes + 255) / 256);
        compute_stuffing_map_kernel<<<grid_stuff, block_stuff>>>(
            d_bitstream, num_full_bytes, d_needs_stuff);
        CHECK(cudaGetLastError());

        thrust::device_ptr<int> needs_ptr(d_needs_stuff);
        thrust::device_ptr<int> stuffed_off_ptr(d_stuffed_offsets);
        thrust::exclusive_scan(needs_ptr, needs_ptr + num_full_bytes, stuffed_off_ptr);
        int num_stuffs = thrust::reduce(needs_ptr, needs_ptr + num_full_bytes);

        total_stuffed_bytes = num_full_bytes + num_stuffs;
        CHECK(cudaMalloc(&d_stuffed, total_stuffed_bytes));
        gpu_stuffing_kernel<<<grid_stuff, block_stuff>>>(
            d_bitstream, d_needs_stuff, d_stuffed_offsets, num_full_bytes, d_stuffed);
        CHECK(cudaGetLastError());

        cudaFree(d_needs_stuff);
        cudaFree(d_stuffed_offsets);
    });

    // D->H: copy final stuffed entropy data
    time_gpu("D->H stuffed", [&]() {
        CHECK(cudaMallocHost(&h_stuffed_pinned, total_stuffed_bytes));
        CHECK(cudaMemcpy(h_stuffed_pinned, d_stuffed, total_stuffed_bytes, cudaMemcpyDeviceToHost));
    });

    printf("Total entropy coded size: %d bytes\n", total_stuffed_bytes);

    // Clean up per-MCU buffers
    cudaFree(d_mcu_outputs);
    cudaFree(d_mcu_sizes);
    cudaFree(d_bit_offsets);
    cudaFree(d_bitstream);
    cudaFree(d_stuffed);

    // ------------------------------------------------------------------
    // 9. Write JPEG file
    // ------------------------------------------------------------------
    time_cpu("File write", [&]() {
        if (!write_jpeg_file(output_path, orig_width, orig_height,
                             h_stuffed_pinned, total_stuffed_bytes,
                             luma_quant_zz, chroma_quant_zz,
                             sampling_mode)) {
            fprintf(stderr, "Failed to write JPEG\n");
            exit(1);
        }
    });

    printf("Output written to: %s\n", output_path);

    auto total_end = std::chrono::high_resolution_clock::now();
    auto total_ms = std::chrono::duration<float, std::milli>(total_end - total_start).count();
    printf("[TIMER] Total end-to-end: %.3f ms\n", total_ms);

    // ------------------------------------------------------------------
    // Cleanup
    // ------------------------------------------------------------------
    time_cpu("Cleanup (free memory)", [&]() {
        cudaFreeHost(h_stuffed_pinned);
        cudaFree(d_bgr); cudaFree(d_y); cudaFree(d_cb); cudaFree(d_cr);
        cudaFree(d_cb_ds); cudaFree(d_cr_ds);
        cudaFree(d_y_zigzag); cudaFree(d_cb_zigzag); cudaFree(d_cr_zigzag);
        cudaFree(d_luma_quant); cudaFree(d_chroma_quant);
        cudaFree(d_mcu_outputs); cudaFree(d_mcu_sizes);
    });

    return 0;
}
