"""Repack the local, unmodified PLE data in the published GGUF layout."""

import hashlib
import json
import struct
from pathlib import Path

from setup_tools.fetch import ROOT
from setup_tools.fetch_lowbit import BASE, FILES


def build():
    _, name, expected = FILES["ple-bf16"]
    dest = BASE / Path(name).name
    if dest.exists():
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file at {dest}")
        print("verified", dest.name, expected)
        return
    index = json.loads((ROOT / "model.safetensors.index.json").read_bytes())["weight_map"]
    with (BASE / Path(FILES["ple"][1]).name).open("rb") as f:
        header = bytearray(f.read(192))
    tensor = b"per_layer_token_embd.weight"
    info = header.index(tensor) + len(tensor)
    if struct.unpack_from("<IQQIQ", header, info) != (2, 128, 160003584, 8, 0):
        raise ValueError("Unexpected Q8_0 table layout")
    struct.pack_into("<I", header, info + 20, 30)  # GGML_TYPE_BF16
    digest = hashlib.sha256(header)
    tmp = dest.with_suffix(".gguf.build")
    with tmp.open("wb") as out:
        out.write(header)
        for i in range(128):
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            with (ROOT / index[key]).open("rb") as f:
                (size,) = struct.unpack("<Q", f.read(8))
                meta = json.loads(f.read(size))[key]
                if meta["dtype"] != "BF16" or meta["shape"] != [1250028, 128]:
                    raise ValueError(key)
                a, b = meta["data_offsets"]
                f.seek(8 + size + a)
                while a < b:
                    buf = f.read(min(b - a, 8 << 20))
                    if not buf:
                        raise EOFError(key)
                    digest.update(buf)
                    out.write(buf)
                    a += len(buf)
            if (i + 1) % 16 == 0:
                print(i + 1, out.tell(), flush=True)
    if digest.hexdigest() != expected:
        raise ValueError(digest.hexdigest())
    tmp.replace(dest)
    print("verified", dest.name, expected)


if __name__ == "__main__":
    build()
