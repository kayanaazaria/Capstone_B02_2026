#!/usr/bin/env python3
import sys

def validate_ht20_null_subcarriers(file_path):
    print(f"Validating hardware CSI format from: {file_path}")
    valid_count = 0
    
    with open(file_path, 'r') as f:
        for line_no, line in enumerate(f, 1):
            if 'CSI_DATA' not in line:
                continue
                
            try:
                b0, b1 = line.index('['), line.rindex(']')
                bracket = line[b0:b1+1]
                
                vals = [int(x) for x in bracket.strip('[]').split(',')]
                assert len(vals) == 128, f"Expected 128 raw ints (64 subcarriers), got {len(vals)}"
                
                im, re = vals[0::2], vals[1::2]
                zero_idx = [i for i in range(64) if im[i] == 0 and re[i] == 0]
                
                expected_nulls = {0, 1, 2, 3, 32, 61, 62, 63}
                assert expected_nulls.issubset(set(zero_idx)), f"Missing structural nulls. Found: {zero_idx}"
                
                valid_count += 1
            except Exception as e:
                print(f"[FAIL] Line {line_no}: {e}")
                sys.exit(1)
                
    print(f"[PASS] Successfully validated {valid_count} frames. Hardware config is strictly HT20.")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python validate_ht20.py <path_to_raw_log>")
        sys.exit(1)
    validate_ht20_null_subcarriers(sys.argv[1])