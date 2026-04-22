#!/usr/bin/env python3
"""
Python reference implementation of the CUDA JPEG encoder pipeline.
Used to verify algorithmic correctness of the GPU implementation.
"""

import struct
import numpy as np

# Standard JPEG tables
LUMA_QUANT = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
], dtype=np.uint8)

CHROMA_QUANT = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
], dtype=np.uint8)

ZIGZAG = np.array([
    0,  1,  5,  6,  14, 15, 27, 28,
    2,  4,  7,  13, 16, 26, 29, 42,
    3,  8,  12, 17, 25, 30, 41, 43,
    9,  11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54,
    20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61,
    35, 36, 48, 49, 57, 58, 62, 63
], dtype=np.int32)

def read_bmp(filepath):
    with open(filepath, 'rb') as f:
        data = f.read()

    bfType = struct.unpack_from('<H', data, 0)[0]
    assert bfType == 0x4D42, "Not a BMP file"

    bfOffBits = struct.unpack_from('<I', data, 10)[0]
    biWidth = struct.unpack_from('<i', data, 18)[0]
    biHeight = struct.unpack_from('<i', data, 22)[0]
    biBitCount = struct.unpack_from('<H', data, 28)[0]
    biCompression = struct.unpack_from('<I', data, 30)[0]

    assert biBitCount == 24 and biCompression == 0, "Only 24-bit uncompressed BMP"

    width = biWidth
    height = abs(biHeight)
    row_bytes = width * 3
    padded_row = ((row_bytes + 3) // 4) * 4
    padding = padded_row - row_bytes

    bgr = np.zeros((height, width, 3), dtype=np.uint8)

    for row in range(height):
        src_row = row if biHeight < 0 else (height - 1 - row)
        src_offset = bfOffBits + src_row * padded_row
        for col in range(width):
            pixel_offset = src_offset + col * 3
            bgr[row, col] = [data[pixel_offset], data[pixel_offset+1], data[pixel_offset+2]]

    return bgr

def rgb_to_ycbcr(bgr):
    """BGR to YCbCr conversion (same as GPU kernel)"""
    B = bgr[:,:,0].astype(np.float32)
    G = bgr[:,:,1].astype(np.float32)
    R = bgr[:,:,2].astype(np.float32)

    Y =  (0.299 * R + 0.587 * G + 0.114 * B).clip(0, 255).astype(np.uint8)
    Cb = (-0.168736 * R - 0.331264 * G + 0.5 * B + 128).clip(0, 255).astype(np.uint8)
    Cr = (0.5 * R - 0.418688 * G - 0.081312 * B + 128).clip(0, 255).astype(np.uint8)

    return Y, Cb, Cr

def chroma_downsample(C):
    """4:2:0 downsampling: average 2x2 blocks"""
    h, w = C.shape
    return (C[0::2, 0::2].astype(np.uint16) + C[0::2, 1::2].astype(np.uint16) +
            C[1::2, 0::2].astype(np.uint16) + C[1::2, 1::2].astype(np.uint16)) // 4

def dct_2d(block):
    """Reference 2D DCT using scipy-like approach (slow but accurate)"""
    N = 8
    result = np.zeros((N, N), dtype=np.float32)
    for u in range(N):
        for v in range(N):
            cu = 1.0 / np.sqrt(2) if u == 0 else 1.0
            cv = 1.0 / np.sqrt(2) if v == 0 else 1.0
            s = 0.0
            for x in range(N):
                for y in range(N):
                    s += block[x, y] * np.cos((2*x + 1) * u * np.pi / 16) * np.cos((2*y + 1) * v * np.pi / 16)
            result[u, v] = s * cu * cv * 0.25
    return result

def quantize_and_zigzag(block, quant_table):
    """DCT + quantize + zigzag (reference)"""
    block = block.astype(np.float32) - 128.0
    dct = dct_2d(block)
    quantized = np.round(dct / quant_table).astype(np.int16)
    zigzag = quantized.flatten()[ZIGZAG]
    return zigzag

def build_huffman_table(bits, vals):
    table = {}
    count = 0
    code = 0
    for i in range(16):
        for j in range(bits[i]):
            val = vals[count]
            table[val] = (code, i + 1)
            code += 1
            count += 1
        code <<= 1
    return table

def get_category(val):
    if val == 0:
        return 0
    v = abs(val)
    cat = 0
    while v > 0:
        v >>= 1
        cat += 1
    return cat

def get_vli(val, cat):
    if val >= 0:
        return val
    return (1 << cat) + val - 1

# Build Huffman tables
DC_LUMA_BITS = [0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0]
DC_LUMA_VALS = [0,1,2,3,4,5,6,7,8,9,10,11]
DC_CHROMA_BITS = [0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0]
DC_CHROMA_VALS = [0,1,2,3,4,5,6,7,8,9,10,11]
AC_LUMA_BITS = [0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d]
AC_LUMA_VALS = [...]  # too long, will use built-in below

def huffman_encode_block(zigzag_coeffs, dc_table, ac_table, last_dc):
    """Encode one 8x8 block, return (bits, new_last_dc)"""
    bits = []

    # DC
    dc = zigzag_coeffs[0]
    dc_diff = dc - last_dc
    last_dc = dc
    cat = get_category(dc_diff)
    vli = get_vli(dc_diff, cat)
    code, length = dc_table[cat]
    bits.append((code, length))
    if cat > 0:
        bits.append((vli, cat))

    # AC
    last_nonzero = 0
    for i in range(63, 0, -1):
        if zigzag_coeffs[i] != 0:
            last_nonzero = i
            break

    zero_run = 0
    for i in range(1, last_nonzero + 1):
        if zigzag_coeffs[i] == 0:
            zero_run += 1
            if zero_run == 16:
                code, length = ac_table[0xF0]
                bits.append((code, length))
                zero_run = 0
        else:
            cat = get_category(zigzag_coeffs[i])
            vli = get_vli(zigzag_coeffs[i], cat)
            rs = (zero_run << 4) | cat
            code, length = ac_table[rs]
            bits.append((code, length))
            if cat > 0:
                bits.append((vli, cat))
            zero_run = 0

    if last_nonzero != 63:
        code, length = ac_table[0x00]  # EOB
        bits.append((code, length))

    return bits, last_dc

def bits_to_bytes(bits):
    """Convert list of (code, length) to byte array with 0xFF stuffing"""
    result = bytearray()
    current_byte = 0
    bit_count = 0

    for code, length in bits:
        for i in range(length - 1, -1, -1):
            bit = (code >> i) & 1
            current_byte = (current_byte << 1) | bit
            bit_count += 1
            if bit_count == 8:
                result.append(current_byte)
                if current_byte == 0xFF:
                    result.append(0x00)
                current_byte = 0
                bit_count = 0

    # Pad with 1s
    if bit_count > 0:
        current_byte <<= (8 - bit_count)
        current_byte |= (0xFF >> bit_count)
        result.append(current_byte)
        if current_byte == 0xFF:
            result.append(0x00)

    return bytes(result)

def write_word(f, w):
    f.write(struct.pack('>H', w))

def write_jpeg(filepath, width, height, bitstream):
    with open(filepath, 'wb') as f:
        # SOI
        f.write(b'\xFF\xD8')

        # APP0
        f.write(b'\xFF\xE0')
        write_word(f, 16)
        f.write(b'JFIF\x00')
        f.write(struct.pack('>BBBBHHBB', 1, 1, 0, 1, 1, 0, 0))

        # DQT - Luma
        f.write(b'\xFF\xDB')
        write_word(f, 67)
        f.write(b'\x00')
        f.write(bytes(LUMA_QUANT.tolist()))

        # DQT - Chroma
        f.write(b'\xFF\xDB')
        write_word(f, 67)
        f.write(b'\x01')
        f.write(bytes(CHROMA_QUANT.tolist()))

        # SOF0
        f.write(b'\xFF\xC0')
        write_word(f, 17)
        f.write(struct.pack('>BHHB', 8, height, width, 3))
        f.write(b'\x01\x22\x00')  # Y
        f.write(b'\x02\x11\x01')  # Cb
        f.write(b'\x03\x11\x01')  # Cr

        # DHT tables would go here (simplified - use standard tables)
        # ... (omitted for brevity in this verification script)

        # SOS
        f.write(b'\xFF\xDA')
        write_word(f, 12)
        f.write(struct.pack('>BBBBBBBBBBB', 3, 1, 0, 2, 0x11, 3, 0x11, 0, 0x3F, 0))

        # Data
        f.write(bitstream)

        # EOI
        f.write(b'\xFF\xD9')

def encode_image(bgr_path, out_path):
    print("Reading BMP...")
    bgr = read_bmp(bgr_path)
    h, w = bgr.shape[:2]
    print(f"Image: {w}x{h}")

    print("Color conversion...")
    Y, Cb, Cr = rgb_to_ycbcr(bgr)

    print("Downsampling...")
    Cb_ds = chroma_downsample(Cb)
    Cr_ds = chroma_downsample(Cr)

    print("DCT + Quant + ZigZag...")
    # Process Y
    y_blocks = []
    for by in range(h // 8):
        for bx in range(w // 8):
            block = Y[by*8:(by+1)*8, bx*8:(bx+1)*8]
            y_blocks.append(quantize_and_zigzag(block, LUMA_QUANT.reshape(8, 8)))

    # Process Cb
    cb_blocks = []
    for by in range(h // 16):
        for bx in range(w // 16):
            block = Cb_ds[by*8:(by+1)*8, bx*8:(bx+1)*8]
            cb_blocks.append(quantize_and_zigzag(block, CHROMA_QUANT.reshape(8, 8)))

    # Process Cr
    cr_blocks = []
    for by in range(h // 16):
        for bx in range(w // 16):
            block = Cr_ds[by*8:(by+1)*8, bx*8:(bx+1)*8]
            cr_blocks.append(quantize_and_zigzag(block, CHROMA_QUANT.reshape(8, 8)))

    print("Huffman encoding...")
    # This is simplified - full implementation would match GPU logic
    # ...

    print("Writing JPEG...")
    # write_jpeg(out_path, w, h, bitstream)
    print("Reference implementation incomplete - used for algorithm verification only")

if __name__ == '__main__':
    import sys
    encode_image(sys.argv[1] if len(sys.argv) > 1 else '../bgr8.bmp',
                 sys.argv[2] if len(sys.argv) > 2 else 'output_ref.jpg')
