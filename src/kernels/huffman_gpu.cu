#include "huffman_gpu.cuh"
#include <cstring>

// Standard JPEG Huffman table definitions (BITS and VALS)
static const uint8_t dc_luma_bits[16]   = {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
static const uint8_t dc_luma_vals[12]   = {0,1,2,3,4,5,6,7,8,9,10,11};

static const uint8_t dc_chroma_bits[16] = {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
static const uint8_t dc_chroma_vals[12] = {0,1,2,3,4,5,6,7,8,9,10,11};

static const uint8_t ac_luma_bits[16]   = {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d};
static const uint8_t ac_luma_vals[162]  = {
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
    0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
    0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
    0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
    0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
    0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
    0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
    0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
    0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};

static const uint8_t ac_chroma_bits[16] = {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77};
static const uint8_t ac_chroma_vals[162]= {
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
    0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
    0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
    0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
    0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
    0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
    0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
    0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
    0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};

// Device constant memory tables
__constant__ HuffmanCode d_dc_luma[12];
__constant__ HuffmanCode d_dc_chroma[12];
__constant__ HuffmanCode d_ac_luma[256];
__constant__ HuffmanCode d_ac_chroma[256];

// Host-side temp tables
static HuffmanCode h_dc_luma[12];
static HuffmanCode h_dc_chroma[12];
static HuffmanCode h_ac_luma[256];
static HuffmanCode h_ac_chroma[256];

static void build_huffman_table(const uint8_t* bits, const uint8_t* vals,
                                 HuffmanCode* table, int table_size) {
    // Clear table
    for (int i = 0; i < table_size; i++) {
        table[i].code = 0;
        table[i].length = 0;
    }

    int count = 0;
    uint16_t code = 0;
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < bits[i]; j++) {
            uint8_t val = vals[count];
            table[val].code = code;
            table[val].length = i + 1;
            code++;
            count++;
        }
        code <<= 1;
    }
}

void init_huffman_tables() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    build_huffman_table(dc_luma_bits,   dc_luma_vals,   h_dc_luma,   12);
    build_huffman_table(dc_chroma_bits, dc_chroma_vals, h_dc_chroma, 12);
    build_huffman_table(ac_luma_bits,   ac_luma_vals,   h_ac_luma,   256);
    build_huffman_table(ac_chroma_bits, ac_chroma_vals, h_ac_chroma, 256);

    cudaMemcpyToSymbol(d_dc_luma,   h_dc_luma,   sizeof(h_dc_luma));
    cudaMemcpyToSymbol(d_dc_chroma, h_dc_chroma, sizeof(h_dc_chroma));
    cudaMemcpyToSymbol(d_ac_luma,   h_ac_luma,   sizeof(h_ac_luma));
    cudaMemcpyToSymbol(d_ac_chroma, h_ac_chroma, sizeof(h_ac_chroma));
}

// ------------------------------------------------------------------
// Device helper functions
// ------------------------------------------------------------------

__device__ inline int get_category(int16_t val) {
    if (val == 0) return 0;
    int v = val < 0 ? -val : val;
    int cat = 0;
    while (v > 0) {
        v >>= 1;
        cat++;
    }
    return cat;
}

__device__ inline uint16_t get_vli(int16_t val, int cat) {
    if (val >= 0) return val;
    return (1 << cat) + val - 1;  // equivalent to val + (2^cat - 1)
}

// Write bits MSB-first into buffer
__device__ inline void write_bits(uint8_t* buf, int& byte_pos, int& bit_pos,
                                   uint16_t code, uint8_t len) {
    for (int i = len - 1; i >= 0; i--) {
        int bit = (code >> i) & 1;
        buf[byte_pos] |= (bit << (7 - bit_pos));
        bit_pos++;
        if (bit_pos == 8) {
            byte_pos++;
            bit_pos = 0;
        }
    }
}

// Encode one 8x8 block (already in zigzag order)
__device__ void encode_block_device(const int16_t* coeffs,
                                     uint8_t* buf, int& byte_pos, int& bit_pos,
                                     const HuffmanCode* dc_table,
                                     const HuffmanCode* ac_table,
                                     int& last_dc) {
    // ---- DC ----
    int16_t dc = coeffs[0];
    int16_t dc_diff = dc - last_dc;
    last_dc = dc;

    int dc_cat = get_category(dc_diff);
    uint16_t dc_vli = get_vli(dc_diff, dc_cat);

    write_bits(buf, byte_pos, bit_pos, dc_table[dc_cat].code, dc_table[dc_cat].length);
    write_bits(buf, byte_pos, bit_pos, dc_vli, dc_cat);

    // ---- AC ----
    int last_nonzero = 0;
    // Find last nonzero AC coefficient
    for (int i = 63; i >= 1; i--) {
        if (coeffs[i] != 0) {
            last_nonzero = i;
            break;
        }
    }

    int zero_run = 0;
    for (int i = 1; i <= last_nonzero; i++) {
        if (coeffs[i] == 0) {
            zero_run++;
            if (zero_run == 16) {
                // ZRL
                write_bits(buf, byte_pos, bit_pos, ac_table[0xF0].code, ac_table[0xF0].length);
                zero_run = 0;
            }
        } else {
            int ac_cat = get_category(coeffs[i]);
            uint16_t ac_vli = get_vli(coeffs[i], ac_cat);
            uint8_t rs = (zero_run << 4) | ac_cat;

            write_bits(buf, byte_pos, bit_pos, ac_table[rs].code, ac_table[rs].length);
            write_bits(buf, byte_pos, bit_pos, ac_vli, ac_cat);
            zero_run = 0;
        }
    }

    // EOB if there are trailing zeros
    if (last_nonzero != 63) {
        write_bits(buf, byte_pos, bit_pos, ac_table[0x00].code, ac_table[0x00].length);
    }
}

// ------------------------------------------------------------------
// GPU Huffman Encode Kernel (many MCUs per block)
// ------------------------------------------------------------------
__global__ void huffman_encode_mcu_kernel(
    const int16_t* y_coeffs,     // [num_y_blocks][64]
    const int16_t* cb_coeffs,    // [num_c_blocks][64]
    const int16_t* cr_coeffs,    // [num_c_blocks][64]
    int mcus_x, int mcus_y,
    uint8_t* mcu_outputs,        // [num_mcus][MAX_MCU_OUTPUT_BYTES]
    int* mcu_sizes,              // [num_mcus]
    int y_blocks_per_mcu
) {
    int num_mcus = mcus_x * mcus_y;
    int mcu_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    int y_blocks_per_row = mcus_x * ((y_blocks_per_mcu == 1) ? 1 : 2);
    int c_blocks_per_row = mcus_x;

    for (; mcu_idx < num_mcus; mcu_idx += stride) {
        int mcu_x = mcu_idx % mcus_x;
        int mcu_y = mcu_idx / mcus_x;

        uint8_t* out_ptr = mcu_outputs + mcu_idx * MAX_MCU_OUTPUT_BYTES;
        int byte_pos = 0;
        int bit_pos = 0;

        // ---- Process Y blocks ----
        for (int yb = 0; yb < y_blocks_per_mcu; yb++) {
            int last_dc_y = 0;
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
            const int16_t* coeff = y_coeffs + block_idx * 64;
            encode_block_device(coeff, out_ptr, byte_pos, bit_pos,
                                d_dc_luma, d_ac_luma, last_dc_y);
        }

        // ---- Process Cb ----
        {
            int last_dc_cb = 0;
            int block_idx = mcu_y * c_blocks_per_row + mcu_x;
            const int16_t* coeff = cb_coeffs + block_idx * 64;
            encode_block_device(coeff, out_ptr, byte_pos, bit_pos,
                                d_dc_chroma, d_ac_chroma, last_dc_cb);
        }

        // ---- Process Cr ----
        {
            int last_dc_cr = 0;
            int block_idx = mcu_y * c_blocks_per_row + mcu_x;
            const int16_t* coeff = cr_coeffs + block_idx * 64;
            encode_block_device(coeff, out_ptr, byte_pos, bit_pos,
                                d_dc_chroma, d_ac_chroma, last_dc_cr);
        }

        mcu_sizes[mcu_idx] = byte_pos * 8 + bit_pos;  // total bits
    }
}

// ------------------------------------------------------------------
// Compact kernel: copy used bytes from per-MCU buffers to continuous buffer
// mcu_sizes is in BITS; used_bytes = (bits + 7) / 8
// ------------------------------------------------------------------
__global__ void compact_mcu_kernel(
    const uint8_t* mcu_outputs,
    const int* mcu_sizes,
    const int* mcu_offsets,
    int num_mcus,
    uint8_t* out_buffer
) {
    int mcu_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (mcu_idx >= num_mcus) return;

    const uint8_t* src = mcu_outputs + mcu_idx * MAX_MCU_OUTPUT_BYTES;
    uint8_t* dst = out_buffer + mcu_offsets[mcu_idx];
    int size_bytes = (mcu_sizes[mcu_idx] + 7) / 8;

    for (int i = 0; i < size_bytes; i++) {
        dst[i] = src[i];
    }
}

// ------------------------------------------------------------------
// GPU bit-level compaction kernel
// Each thread handles one MCU. Source bytes are written into the global
// bitstream via atomicOr on 32-bit words. Since d_mcu_outputs is zero-
// initialized and only valid bits are set, ORing overlapping writes is safe.
// ------------------------------------------------------------------
__device__ inline void atomic_or_byte(uint8_t* buf, int byte_idx, uint8_t val) {
    unsigned int* word_ptr = (unsigned int*)(buf + (byte_idx & ~3));
    int byte_in_word = byte_idx & 3;
    unsigned int mask = ((unsigned int)val) << (byte_in_word * 8);
    atomicOr(word_ptr, mask);
}

__global__ void gpu_bit_compaction_kernel(
    const uint8_t* mcu_outputs,
    const int* mcu_sizes,
    const int* bit_offsets,
    int num_mcus,
    uint8_t* out_bitstream
) {
    int mcu_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (; mcu_idx < num_mcus; mcu_idx += stride) {
        const uint8_t* src = mcu_outputs + mcu_idx * MAX_MCU_OUTPUT_BYTES;
        int total_bits = mcu_sizes[mcu_idx];
        int global_bit_start = bit_offsets[mcu_idx];
        int num_src_bytes = (total_bits + 7) / 8;

        for (int s = 0; s < num_src_bytes; s++) {
            int valid_bits = min(8, total_bits - s * 8);
            if (valid_bits <= 0) break;

            uint8_t src_val = src[s];
            int gbit_start = global_bit_start + s * 8;

            int dst_byte0 = gbit_start / 8;
            int dst_bit0 = 7 - (gbit_start % 8);  // MSB-first position in target byte

            // Extract valid bits from top of source byte
            uint8_t valid_val = src_val >> (8 - valid_bits);

            if (dst_bit0 >= valid_bits - 1) {
                // All bits fit in one target byte
                int shift = dst_bit0 - (valid_bits - 1);
                uint8_t byte_val = valid_val << shift;
                atomic_or_byte(out_bitstream, dst_byte0, byte_val);
            } else {
                // Spans two target bytes
                int bits_in_first = dst_bit0 + 1;
                int bits_in_second = valid_bits - bits_in_first;

                // First target byte: top bits_in_first bits
                uint8_t first_val = valid_val >> bits_in_second;
                int shift0 = dst_bit0 - (bits_in_first - 1);
                uint8_t byte_val0 = first_val << shift0;
                atomic_or_byte(out_bitstream, dst_byte0, byte_val0);

                // Second target byte: bottom bits_in_second bits
                uint8_t second_val = valid_val & ((1u << bits_in_second) - 1);
                int shift1 = 7 - (bits_in_second - 1);
                uint8_t byte_val1 = second_val << shift1;
                atomic_or_byte(out_bitstream, dst_byte0 + 1, byte_val1);
            }
        }
    }
}

// Fill remaining bits of the last byte with 1s if total_bits is not byte-aligned.
__global__ void align_last_byte_kernel(
    uint8_t* bitstream,
    int total_bits
) {
    if (threadIdx.x != 0) return;
    if (total_bits % 8 == 0) return;

    int last_byte = total_bits / 8;
    int remaining = 8 - (total_bits % 8);
    bitstream[last_byte] |= (0xFF >> (8 - remaining));
}

// Mark bytes that need 0xFF stuffing.
__global__ void compute_stuffing_map_kernel(
    const uint8_t* bitstream,
    int num_bytes,
    int* needs_stuff
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    needs_stuff[idx] = (bitstream[idx] == 0xFF) ? 1 : 0;
}

// Write stuffed bytes: copy each byte and insert 0x00 after 0xFF.
// stuffed_offsets is exclusive prefix sum of needs_stuff (number of stuffs before idx).
// Output position for byte idx is: idx + stuffed_offsets[idx]
__global__ void gpu_stuffing_kernel(
    const uint8_t* bitstream,
    const int* needs_stuff,
    const int* stuffed_offsets,
    int num_bytes,
    uint8_t* out_stuffed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;

    int dst_idx = idx + stuffed_offsets[idx];
    out_stuffed[dst_idx] = bitstream[idx];
    if (needs_stuff[idx]) {
        out_stuffed[dst_idx + 1] = 0x00;
    }
}
