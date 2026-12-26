from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from moe_turbo import image, load

EMBEDDINGS = "/tmp/moe-turbo-scripted-embeddings.bin"


def encoded(format_name="PNG", color=(200, 30, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), color).save(buffer, format=format_name)
    return buffer.getvalue()


def test_image_helper_accepts_paths_bytes_and_data_urls(tmp_path):
    raw = encoded()
    expected = {
        "type": "image",
        "source": "data:image/png;base64," + base64.b64encode(raw).decode("ascii"),
    }
    path = tmp_path / "dot.png"
    path.write_bytes(raw)
    assert image(path) == expected
    assert image(str(path)) == expected
    assert image(raw) == expected
    assert image(bytearray(raw)) == expected
    assert image(memoryview(raw)) == expected
    assert image(expected["source"]) == expected
    part = {"type": "image_url", "image_url": {"url": expected["source"]}}
    copied = image(part)
    assert copied == part
    assert copied is not part
    assert image(encoded("JPEG"))["source"].startswith("data:image/jpeg;base64,")


def test_image_helper_rejects_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        image(b"not an image at all")
    with pytest.raises(ValueError):
        image(b"")
    with pytest.raises(ValueError):
        image("data:text/plain;base64,AAAA")
    with pytest.raises(ValueError):
        image("data:image/png;base64")
    with pytest.raises(ValueError):
        image({"type": "text", "text": "hi"})
    with pytest.raises(TypeError):
        image(123)
    with pytest.raises(FileNotFoundError):
        image(tmp_path / "missing.png")


def test_image_projection_reaches_media_and_encoder(rig):
    model = load()
    try:
        rig.engine.output = "a red square"
        part = image(encoded())
        messages = [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, part]}]
        reply = model.generate(messages, effort="off")
        assert reply.text == "a red square"
        assert len(rig.fake_media.calls) == 1
        request = rig.engine.last
        assert request.media == EMBEDDINGS
        assert request.image_keys == ("key-0",)
        assert request.image_pad == model.runtime.codec.special["<|image_pad|>"]
        assert request.ids.count(request.image_pad) == 4
        prompt = model.runtime.codec.decode(request.ids)
        assert "What is this?" in prompt

        rig.engine.output = "plain"
        model.generate("hello", effort="off")
        assert rig.engine.last.media is None
        assert rig.engine.last.image_pad is None
        assert rig.engine.last.ids.count(model.runtime.codec.special["<|image_pad|>"]) == 0
    finally:
        model.close()


def test_chat_image_turns_keep_media_in_history(rig):
    model = load()
    try:
        chat = model.chat(effort="off")
        raw = encoded()
        rig.engine.output = "seen"
        chat.send("Describe this", images=raw)
        user_message = chat.messages[-2]
        assert [part["type"] for part in user_message["content"]] == ["text", "image"]
        assert user_message["content"][0]["text"] == "Describe this"
        assert chat.messages[-1] == {"role": "assistant", "content": "seen"}
        assert rig.engine.last.media == EMBEDDINGS
        assert rig.engine.last.image_keys == ("key-0",)

        rig.engine.output = "again"
        chat.send("And now?", images=[raw, encoded("JPEG")])
        user_message = chat.messages[-2]
        assert [part["type"] for part in user_message["content"]] == [
            "text",
            "image",
            "image",
        ]
        assert rig.engine.last.image_keys == ("key-0", "key-1", "key-2")
        assert rig.engine.last.ids.count(model.runtime.codec.special["<|image_pad|>"]) == 12

        rig.engine.output = "described"
        reply = chat.send([{"type": "text", "text": "look"}, image(raw)])
        assert reply.text == "described"
        assert rig.engine.last.image_keys == ("key-0", "key-1", "key-2", "key-3")
    finally:
        model.close()


def test_chat_image_validation_keeps_history(rig, tmp_path):
    model = load()
    try:
        chat = model.chat(effort="off")
        with pytest.raises(ValueError):
            chat.send(None, images=encoded())
        with pytest.raises(ValueError):
            chat.send([{"type": "text", "text": "x"}], images=encoded())
        with pytest.raises(ValueError):
            chat.send("bad image", images=b"not-an-image")
        with pytest.raises(FileNotFoundError):
            chat.send("missing", images=tmp_path / "missing.png")
        assert chat.messages == []
        assert rig.engine.started == 0
        rig.engine.output = "ok"
        assert chat.send("text only").text == "ok"
    finally:
        model.close()
