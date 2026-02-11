#!/usr/bin/env python3
"""
Find files common in both CSV lists by their SHA256 checksum.
Input files are in the format: path,sha256sum
where path may contain spaces, commas, and non-ASCII characters.
"""

import sys
from collections import defaultdict


def parse_csv_line(line):
    """
    Parse a line in format 'path,sha256sum'.
    SHA256 checksum is always 64 hex characters after the last comma.
    """
    line = line.rstrip('\n\r')
    if not line:
        return None, None
    
    # Find the last comma
    last_comma_idx = line.rfind(',')
    if last_comma_idx == -1:
        return None, None
    
    path = line[:last_comma_idx]
    checksum = line[last_comma_idx + 1:]
    
    # Validate checksum (should be 64 hex characters)
    if len(checksum) == 64 and all(c in '0123456789abcdef' for c in checksum.lower()):
        return path, checksum
    
    return None, None


def read_csv_file(filename):
    """
    Read a CSV file and return a dictionary mapping checksums to list of paths.
    """
    checksum_to_paths = defaultdict(list)
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                path, checksum = parse_csv_line(line)
                if path and checksum:
                    checksum_to_paths[checksum].append(path)
                elif line.strip():  # Only warn if line is not empty
                    print(f"Warning: Could not parse line {line_num} in {filename}", 
                          file=sys.stderr)
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading '{filename}': {e}", file=sys.stderr)
        sys.exit(1)
    
    return checksum_to_paths


def main():
    file1 = 'list.csv'
    file2 = 'sums-clue.csv'
    
    # Read both files
    checksums1 = read_csv_file(file1)
    checksums2 = read_csv_file(file2)
    
    # Find common checksums
    common_checksums = set(checksums1.keys()) & set(checksums2.keys())
    
    if not common_checksums:
        print("No common files found", file=sys.stderr)
        return
    
    # Print pairs of paths with the same checksum
    print(f"# Found {len(common_checksums)} common checksum(s)", file=sys.stderr)
    print(f"# Format: checksum | path_from_{file1} | path_from_{file2}", file=sys.stderr)
    
    for checksum in sorted(common_checksums):
        paths1 = checksums1[checksum]
        paths2 = checksums2[checksum]
        
        # Print all combinations of paths with this checksum
        for p1 in paths1:
            for p2 in paths2:
                print(f"{p1}")


if __name__ == '__main__':
    main()
