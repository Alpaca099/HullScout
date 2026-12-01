#!/usr/bin/env bash
set -euo pipefail

out=${1:-build}
k=${2:-10}
repo="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$out/dependencies"
out="$(cd "$out" && pwd)"

pinned_checkout() {
    local url=$1 revision=$2 destination=$3
    if ! git -C "$destination" rev-parse --verify HEAD >/dev/null 2>&1; then
        [[ -e "$destination/.git" ]] || git init -q "$destination"
        git -C "$destination" fetch --depth 1 "$url" "$revision"
        git -C "$destination" checkout --detach -q FETCH_HEAD
    fi
    if [[ "$(git -C "$destination" rev-parse HEAD)" != "$revision" ]]; then
        echo "Unexpected pinned dependency revision: $destination" >&2
        exit 1
    fi
}

faiss="${FAISS_SOURCE:-$out/dependencies/faiss}"
rabitq="${RABITQ_SOURCE:-$out/dependencies/rabitq}"
if [[ -z "${FAISS_SOURCE:-}" ]]; then
    pinned_checkout https://github.com/facebookresearch/faiss.git 943d08bdad7946b22f56d040756669ee444dd681 "$faiss"
fi
if [[ -z "${RABITQ_SOURCE:-}" ]]; then
    pinned_checkout https://github.com/VectorDB-NTU/RaBitQ-Library.git 2122ab212d10416aa2601d47f9456316f74d8041 "$rabitq"
fi
faiss="$(cd "$faiss" && pwd)"
rabitq="$(cd "$rabitq" && pwd)"
cmake -S "$repo" -B "$out" -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
    -DRABITQ_SOURCE="$rabitq" -DFAISS_SOURCE="$faiss" -DHULLSCOUT_K="$k"
cmake --build "$out" --parallel "${BUILD_THREADS:-8}"
