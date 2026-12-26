from __future__ import annotations

import io

import av
from PIL import Image


def color_changes(first="red", last="blue"):
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as movie:
        stream = movie.add_stream("mpeg4", rate=2)
        stream.width = 256
        stream.height = 256
        stream.pix_fmt = "yuv420p"
        for color in [first, first, last, last]:
            frame = av.VideoFrame.from_image(Image.new("RGB", (256, 256), color))
            for packet in stream.encode(frame):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    return buf.getvalue()
