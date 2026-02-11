#!/usr/bin/env bash
set -euo pipefail

root="${1:-.}"

find "$root" -type f -print0 |
while IFS= read -r -d '' file; do
    # compute sha256
    sum=$(sha256sum -- "$file" | awk '{print $1}')

    # print relative path
    rel="${file#"$root"/}"
    printf '%s,%s\n' "$rel" "$sum"
done
