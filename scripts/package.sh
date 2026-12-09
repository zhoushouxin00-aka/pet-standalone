#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    printf 'Usage: %s output.tar.gz\n' "$0" >&2
    exit 2
fi

output=$(realpath -m -- "$1")
if [[ "$output" != *.tar.gz || -e "$output" || -L "$output" ]]; then
    printf 'Choose a new .tar.gz path: %s\n' "$output" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
data=data/omat24-1pct
files=(
    .gitignore .python-version pyproject.toml uv.lock readme.md
    configs/pet.yaml configs/conservative.yaml configs/smoke.yaml
    scripts/prepare_data.py scripts/train.py scripts/predict.py scripts/relax.py
    scripts/_ase_io.py scripts/package.sh
    "$data/README.md" "$data/manifest.json" "$data/SHA256SUMS"
)
while read -r hash relative; do
    if [[ ! "$hash" =~ ^[a-f0-9]{64}$ ||
          ! "$relative" =~ ^raw/(train|val|test)/[a-zA-Z0-9-]+/(train\.aselmdb|val\.aselmdb|test\.aselmdb|metadata\.npz)$ ]]; then
        printf 'Invalid data entry: %s\n' "$relative" >&2
        exit 1
    fi
    files+=("$data/$relative")
done < "$data/SHA256SUMS"

for file in "${files[@]}"; do
    if [[ ! -f "$file" || "$(realpath -e -- "$file")" != "$root/$file" ]]; then
        printf 'Expected a regular file within the repository: %s\n' "$file" >&2
        exit 1
    fi
done
(cd -- "$data" && sha256sum --check --quiet SHA256SUMS)

temporary=$(mktemp -- "$output.tmp.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
tar --create --file="$temporary" --use-compress-program='gzip -1 -n' \
    --format=gnu --mtime='@0' --owner=0 --group=0 --numeric-owner --mode=0644 \
    --transform='s|^|pet-standalone/|' -- "${files[@]}"
ln -T -- "$temporary" "$output"
printf 'Created %s\n' "$output"
sha256sum -- "$output"
