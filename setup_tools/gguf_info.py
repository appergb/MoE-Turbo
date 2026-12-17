"""Read small GGUF metadata and copy original quantized tensors without dequantizing."""

import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SCALAR_SIZES = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    30: "BF16",
}


@dataclass
class Tensor:
    name: str
    shape: tuple
    type: int
    offset: int
    meta: int
    size: int = 0


class GGUF:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as f:

            def read(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

            def string():
                return f.read(read("Q")[0]).decode("utf-8")

            def skip(kind):
                if kind == 8:
                    f.seek(read("Q")[0], 1)
                elif kind == 9:
                    subtype, n = read("IQ")
                    if subtype < len(SCALAR_SIZES) and SCALAR_SIZES[subtype]:
                        f.seek(n * SCALAR_SIZES[subtype], 1)
                    else:
                        for _ in range(n):
                            skip(subtype)
                else:
                    f.seek(SCALAR_SIZES[kind], 1)

            magic, rev, nt, nk = read("4sIQQ")
            assert (magic, rev) == (b"GGUF", 3)
            alignment = 32
            for _ in range(nk):
                key = string()
                (kind,) = read("I")
                if key == "general.alignment":
                    assert kind == 4
                    (alignment,) = read("I")
                else:
                    skip(kind)
            tensors = []
            for _ in range(nt):
                name = string()
                shape = read("Q" * read("I")[0])
                meta = f.tell()
                q, offset = read("IQ")
                tensors.append(Tensor(name, shape, q, offset, meta))
            self.start = ((f.tell() + alignment - 1) // alignment) * alignment
            self.alignment = alignment
            f.seek(0)
            self.header = f.read(self.start)
            tensors.sort(key=lambda t: t.offset)
            for i, t in enumerate(tensors):
                end = tensors[i + 1].offset if i + 1 < nt else self.path.stat().st_size - self.start
                t.size = end - t.offset
                assert t.size > 0 and t.offset % alignment == 0
            self.tensors = {t.name: t for t in tensors}
            assert len(self.tensors) == nt

    def describe(self):
        by_type = Counter()
        by_group = Counter()
        for t in self.tensors.values():
            kind = TYPES.get(t.type, t.type)
            by_type[kind] += t.size
            group = t.name.split(".")[2] if t.name.startswith("blk") else t.name
            if "_exps" in group or not t.name.startswith("blk"):
                by_group[(group, kind)] += t.size
        print(
            self.path.name,
            self.start,
            len(self.tensors),
            {k: round(v / 2**20) for k, v in by_type.most_common()},
        )
        print({k: round(v / 2**20) for k, v in by_group.most_common(13)})


if __name__ == "__main__":
    import sys

    from qwen_local.lowbit_engine import model_path

    for key in sys.argv[1:] or ("q4", "q5", "iq3"):
        GGUF(model_path(key)).describe()
