import json
import struct
import types
from pathlib import Path

import numpy as np
import pytest


def _read_safetensors_raw(path: Path):
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    payload = data[8 + header_len :]
    return header, payload


def test_normalize_tensor_name_strips_known_prefixes():
    from gguf_to_safetensors import normalize_tensor_name

    assert normalize_tensor_name("model.diffusion_model.img_in.weight") == "img_in.weight"
    assert normalize_tensor_name("diffusion_model.proj_out.weight") == "proj_out.weight"
    assert normalize_tensor_name("transformer_blocks.0.attn.to_q.weight") == "transformer_blocks.0.attn.to_q.weight"


def test_float32_to_bf16_u16_roundtrip_accuracy():
    from gguf_to_safetensors import bf16_u16_to_float32, float32_to_bf16_u16

    arr = np.array([[0.0, -1.5, 3.1415927], [1e-4, -42.25, float("inf")]], dtype=np.float32)
    u16 = float32_to_bf16_u16(arr)
    assert u16.dtype == np.uint16
    assert u16.shape == arr.shape
    restored = bf16_u16_to_float32(u16)
    np.testing.assert_allclose(restored[:2, :3], arr[:2, :3], rtol=1e-2, atol=1e-6)
    assert np.isinf(restored[1, 2])


def test_streaming_safetensors_writer_produces_valid_file(tmp_path):
    from gguf_to_safetensors import bf16_u16_to_float32, float32_to_bf16_u16, write_streaming_safetensors

    w1 = np.arange(6, dtype=np.float32).reshape(2, 3)
    w2 = np.array([1.0, -2.0], dtype=np.float32)
    items = [
        ("img_in.weight", (2, 3), "BF16", lambda: float32_to_bf16_u16(w1).tobytes()),
        ("bias", (2,), "F32", lambda: w2.tobytes()),
    ]
    out_path = tmp_path / "model.safetensors"
    write_streaming_safetensors(out_path, items, metadata={"format": "pt", "source": "test"})

    header, payload = _read_safetensors_raw(out_path)
    assert header["__metadata__"] == {"format": "pt", "source": "test"}
    assert header["img_in.weight"]["dtype"] == "BF16"
    assert header["img_in.weight"]["shape"] == [2, 3]
    s0, e0 = header["img_in.weight"]["data_offsets"]
    assert e0 - s0 == 2 * 3 * 2
    got_w1 = bf16_u16_to_float32(np.frombuffer(payload[s0:e0], dtype=np.uint16).reshape(2, 3))
    np.testing.assert_allclose(got_w1, w1, rtol=1e-2)

    s1, e1 = header["bias"]["data_offsets"]
    got_w2 = np.frombuffer(payload[s1:e1], dtype=np.float32)
    np.testing.assert_allclose(got_w2, w2)


def test_convert_gguf_to_safetensors_with_reader_and_cache(tmp_path, monkeypatch):
    import gguf_to_safetensors as conv

    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"GGUF")

    fake_qtype_f32 = 0
    fake_qtype_q4 = 2
    fake_qtype_bf16 = 30

    # GGUF stores dims reversed relative to PyTorch shape!
    # PyTorch shape (2, 3) -> GGUF tensor.shape = [3, 2]
    t1 = types.SimpleNamespace(
        name="model.diffusion_model.img_in.weight",
        shape=np.array([3, 2], dtype=np.uint64),
        tensor_type=fake_qtype_q4,
        data=np.zeros((2, 3), dtype=np.uint8),
    )
    t2 = types.SimpleNamespace(
        name="model.diffusion_model.norm.weight",
        shape=np.array([4], dtype=np.uint64),
        tensor_type=fake_qtype_bf16,
        data=conv.float32_to_bf16_u16(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)).view(np.uint8),
    )
    t3 = types.SimpleNamespace(
        name="proj_out.bias",
        shape=np.array([2], dtype=np.uint64),
        tensor_type=fake_qtype_f32,
        data=np.array([0.5, -0.5], dtype=np.float32),
    )

    class FakeReader:
        calls = 0

        def __init__(self, path):
            FakeReader.calls += 1
            self.tensors = [t1, t2, t3]

    fake_gguf = types.SimpleNamespace(
        GGUFReader=FakeReader,
        GGMLQuantizationType=types.SimpleNamespace(F32=fake_qtype_f32, F16=1, BF16=fake_qtype_bf16),
        quants=types.SimpleNamespace(
            dequantize=lambda data, qtype: np.arange(6, dtype=np.float32).reshape(2, 3)
        ),
    )
    monkeypatch.setattr(conv, "_import_gguf", lambda: fake_gguf)

    out = conv.convert_gguf_to_safetensors(gguf_file, output_dir=tmp_path)
    assert out.exists()
    assert out.name == "dummy.bf16.safetensors"
    header, payload = _read_safetensors_raw(out)
    assert "img_in.weight" in header
    assert header["img_in.weight"]["shape"] == [2, 3]
    assert header["img_in.weight"]["dtype"] == "BF16"
    assert "norm.weight" in header
    assert header["norm.weight"]["shape"] == [4]
    assert "proj_out.bias" in header

    # Second call should hit cache without re-reading GGUF
    out2 = conv.convert_gguf_to_safetensors(gguf_file, output_dir=tmp_path)
    assert out2 == out
    assert FakeReader.calls == 1
