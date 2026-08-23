#!/usr/bin/env bash
set -euo pipefail

root="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

forbidden=(
  'sobol\.c'
  'sobol_gaussian_avx512'
  'gaussian_.*_values_.*\.h'
  'generate_.*\.py'
  'generate_sobol_debug'
  'generate_sobol_sequence'
)

while IFS= read -r file; do
  for pattern in "${forbidden[@]}"; do
    if grep -En "$pattern" "$file" >/dev/null; then
      echo "black-box boundary violation: $file matches $pattern" >&2
      exit 1
    fi
  done
done < <(find "$root" -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name 'CMakeLists.txt' -o -name '*.md' \))

echo "black-box boundary check passed"
