#!/usr/bin/env bash
# Reconstruct the released PolyStrata tree in a new directory, without touching any existing checkout.
set -euo pipefail
dest=${1:?usage: prepare-source.sh NEW_DIRECTORY}
repo=$(cd "$(dirname "$0")/../.." && pwd)
field() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$repo/native/build-info.json" "$1"
}
patch="$repo/$(field patch_path)"
rev=$(field upstream)
tree=$(field patched_tree)
printf '%s  %s\n' "$(field patch_sha256)" "$patch" | sha256sum -c -
mkdir -- "$dest"
git init -q "$dest"
cd "$dest"
git config core.autocrlf false
git fetch --depth=1 --no-tags "$(field upstream_repo)" "$rev"
git checkout --quiet --detach "$rev"
git apply --index --check "$patch"
git apply --index "$patch"
git diff --cached --check
actual=$(git write-tree)
if [[ "$actual" != "$tree" ]]; then
    echo "Patched tree mismatch: expected $tree, got $actual" >&2
    exit 1
fi
echo "Verified PolyStrata $rev + Turbo patch (tree $tree)"
