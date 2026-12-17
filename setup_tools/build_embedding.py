"""Export only the original token lookup table; no quantization and no expert copy."""

import hashlib
import json
import struct

from setup_tools.fetch import ROOT
from setup_tools.fetch_lowbit import BASE
from setup_tools.gguf_info import GGUF

DEST = BASE / "token-embedding-bf16.gguf"
KEY = "model.language_model.embed_tokens.weight"


def build():
    with (ROOT / "model.safetensors.index.json").open(encoding="utf8") as f:
        source = ROOT / json.load(f)["weight_map"][KEY]
    with source.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(length))[KEY]
        a, b = meta["data_offsets"]
        if meta["shape"] != [248320, 2048] or meta["dtype"] != "BF16" or b - a != 248320 * 4096:
            raise ValueError("Unexpected dimensions or dtype")
        f.seek(8 + length + a)
        name = b"token_embd.weight"
        header = (
            struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name))
            + name
            + struct.pack("<IQQIQ", 2, 2048, 248320, 30, 0)
        )
        header += bytes(-len(header) % 32)
        digest = hashlib.sha256()
        tmp = DEST.with_suffix(".tmp")
        with tmp.open("wb") as out:
            out.write(header)
            while a < b:
                chunk = f.read(min(b - a, 8 << 20))
                if not chunk:
                    raise EOFError(KEY)
                out.write(chunk)
                digest.update(chunk)
                a += len(chunk)
        table = GGUF(tmp)
        assert table.tensors["token_embd.weight"].size == 248320 * 4096
        with tmp.open("rb") as out:
            out.seek(table.start)
            if hashlib.file_digest(out, "sha256").digest() != digest.digest():
                raise ValueError("Token embedding verification failed")
        tmp.replace(DEST)
        print(KEY, digest.hexdigest())


if __name__ == "__main__":
    build()
