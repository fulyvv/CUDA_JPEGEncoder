#!/usr/bin/env python3
"""Verify JPEG file structure and content."""

import struct
import sys

def read_marker(f):
    b = f.read(1)
    while b and b[0] != 0xFF:
        b = f.read(1)
    if not b:
        return None
    marker = f.read(1)
    if not marker:
        return None
    return marker[0]

def verify_jpeg(path):
    with open(path, 'rb') as f:
        data = f.read()

    # Basic checks
    if data[0:2] != b'\xFF\xD8':
        print("ERROR: Missing SOI marker")
        return False
    if data[-2:] != b'\xFF\xD9':
        print("ERROR: Missing EOI marker")
        return False

    # Parse segments
    pos = 2
    segments = []
    sos_found = False
    while pos < len(data) - 2:
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker = data[pos + 1]
        if marker == 0x00 or (0xD0 <= marker <= 0xD9):
            pos += 2
            if marker == 0xDA:  # SOS
                sos_found = True
                # Skip entropy data until next marker
                entropy_start = pos
                while pos < len(data) - 1:
                    if data[pos] == 0xFF and data[pos+1] != 0x00:
                        break
                    pos += 1
                entropy_len = pos - entropy_start
                segments.append(('SOS_DATA', entropy_len, entropy_start))
            continue
        if marker == 0xD9:  # EOI
            break

        length = struct.unpack_from('>H', data, pos + 2)[0]
        seg_data = data[pos+4:pos+2+length]
        segments.append((marker, length, seg_data))
        pos += 2 + length

    print(f"File: {path}")
    print(f"Total size: {len(data)} bytes")
    print(f"Segments found: {len(segments)}")

    marker_names = {
        0xE0: 'APP0', 0xDB: 'DQT', 0xC0: 'SOF0',
        0xC4: 'DHT', 0xDA: 'SOS'
    }

    dht_count = 0
    dqt_count = 0
    width, height = 0, 0

    for seg in segments:
        marker, length, data_seg = seg
        if isinstance(marker, int):
            name = marker_names.get(marker, f'0x{marker:02X}')
            print(f"  {name}: length={length}")
            if marker == 0xC0:  # SOF0
                precision, height, width, comps = struct.unpack_from('>BHHB', data_seg, 0)
                print(f"    Image: {width}x{height}, precision={precision}, components={comps}")
                for i in range(comps):
                    cid, sampling, qid = struct.unpack_from('>BBB', data_seg, 6 + i*3)
                    print(f"    Component {cid}: sampling=0x{sampling:02X}, quant_table={qid}")
            elif marker == 0xC4:  # DHT
                dht_count += 1
                tc_th = data_seg[0]
                tc = tc_th >> 4
                th = tc_th & 0x0F
                print(f"    Table class={'DC' if tc==0 else 'AC'}, id={th}")
            elif marker == 0xDB:  # DQT
                dqt_count += 1
                qid = data_seg[0]
                print(f"    Quant table id={qid}")
        else:
            print(f"  {marker}: {length} bytes")

    print(f"\nVerification:")
    print(f"  SOI present: YES")
    print(f"  EOI present: YES")
    print(f"  APP0 present: {'YES' if any(s[0]==0xE0 for s in segments if isinstance(s[0], int)) else 'NO'}")
    print(f"  DQT count: {dqt_count} (expected 2)")
    print(f"  SOF0 present: {'YES' if any(s[0]==0xC0 for s in segments if isinstance(s[0], int)) else 'NO'}")
    print(f"  DHT count: {dht_count} (expected 4)")
    print(f"  SOS present: {'YES' if sos_found else 'NO'}")
    print(f"  Image dimensions: {width}x{height}")
    print(f"  Entropy data size: {next((s[1] for s in segments if s[0]=='SOS_DATA'), 0)} bytes")

    # Verify no consecutive 0xFF without stuffing in entropy data only
    # Find entropy data range
    entropy_start = 0
    entropy_end = len(data)
    for seg in segments:
        if seg[0] == 'SOS_DATA':
            entropy_start = seg[2]
            entropy_end = seg[2] + seg[1]
            break

    ff_count = 0
    for i in range(entropy_start, entropy_end - 1):
        if data[i] == 0xFF:
            if data[i+1] == 0x00:
                continue  # valid stuffing
            if 0xD0 <= data[i+1] <= 0xD9 or data[i+1] >= 0xE0 or data[i+1] in [0xC0, 0xC1, 0xC4, 0xDB, 0xDA]:
                continue  # valid marker
            ff_count += 1
    print(f"  Invalid 0xFF sequences: {ff_count}")

    return ff_count == 0 and dht_count == 4 and dqt_count == 2 and width == 2048 and height == 2048

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else '../output.jpg'
    ok = verify_jpeg(path)
    print(f"\n{'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
