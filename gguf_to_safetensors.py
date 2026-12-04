"""Streaming GGUF-to-BF16-Safetensors converter for multi-model TPU workflows."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

_KNOWN_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


def _import_gguf():
    import gguf

    return gguf


def normalize_tensor_name(name: str, prefixes: tuple[str, ...] = _KNOWN_PREFIXES) -> str:
    """Strip common ComfyUI/GGUF wrapper prefixes so keys match Diffusers single-file loaders."""
    for prefix in prefixes:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def float32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert a float32 array to IEEE-754 bfloat16 stored as uint16 (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = np.isnan(f32)
    rounding_bias = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        bf16 = np.where(is_nan, np.uint16(0x7FC0), bf16)
    return bf16


def bf16_u16_to_float32(u16: np.ndarray) -> np.ndarray:
    """Convert uint16-packed bfloat16 values back to float32."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def write_streaming_safetensors(
    output_path: str | Path,
    items: Iterable[tuple[str, tuple[int, ...], str, Callable[[], bytes]]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Stream tensors one by one to a valid `.safetensors` file without holding all weights in RAM."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")

    item_list = list(items)
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    expected_sizes: list[int] = []
    for name, shape, dtype, _ in item_list:
        if dtype not in _DTYPE_BYTES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name}")
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        expected_sizes.append(nbytes)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    try:
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for (name, _, _, get_bytes), expected in zip(item_list, expected_sizes):
                chunk = get_bytes()
                if len(chunk) != expected:
                    raise ValueError(f"Tensor {name} byte size mismatch: got {len(chunk)}, expected {expected}")
                f.write(chunk)
        os.replace(tmp, out)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return out


def _tensor_to_bf16_bytes(tensor, gguf_mod) -> bytes:
    shape = tuple(int(v) for v in reversed(tensor.shape))
    qtype = tensor.tensor_type
    qtypes = gguf_mod.GGMLQuantizationType

    if qtype == qtypes.BF16:
        raw = np.ascontiguousarray(tensor.data).view(np.uint16).reshape(shape)
        return raw.tobytes()
    if qtype == qtypes.F32:
        arr = np.ascontiguousarray(tensor.data, dtype=np.float32).reshape(shape)
        return float32_to_bf16_u16(arr).tobytes()
    if qtype == qtypes.F16:
        arr = np.ascontiguousarray(tensor.data, dtype=np.float16).astype(np.float32).reshape(shape)
        return float32_to_bf16_u16(arr).tobytes()

    dequant = gguf_mod.quants.dequantize(tensor.data, qtype)
    arr = np.ascontiguousarray(dequant, dtype=np.float32).reshape(shape)
    return float32_to_bf16_u16(arr).tobytes()


def convert_gguf_to_safetensors(
    gguf_path: str | Path,
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    strip_prefix: bool = True,
    force: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Convert a `.gguf` checkpoint to a cached BF16 `.safetensors` file (streaming, low RAM)."""
    src = Path(gguf_path)
    if not src.exists():
        raise FileNotFoundError(f"GGUF file not found: {src}")

    if output_path is not None:
        out = Path(output_path)
    else:
        target_dir = Path(output_dir) if output_dir is not None else src.parent
        out = target_dir / f"{src.stem}.bf16.safetensors"

    if not force and out.exists() and out.stat().st_size > 8:
        return out

    gguf_mod = _import_gguf()
    reader = gguf_mod.GGUFReader(str(src))
    total = len(reader.tensors)

    items = []
    for idx, tensor in enumerate(reader.tensors, 1):
        name = normalize_tensor_name(tensor.name) if strip_prefix else tensor.name
        shape = tuple(int(v) for v in reversed(tensor.shape))

        def _make_getter(t=tensor, i=idx, n=name):
            def _get() -> bytes:
                if progress_cb is not None:
                    progress_cb(i, total, n)
                return _tensor_to_bf16_bytes(t, gguf_mod)

            return _get

        items.append((name, shape, "BF16", _make_getter()))

    return write_streaming_safetensors(
        out,
        items,
        metadata={"format": "pt", "converted_from": src.name},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a GGUF checkpoint to BF16 safetensors.")
    parser.add_argument("gguf_path", help="Input .gguf file path")
    parser.add_argument("-o", "--output", default=None, help="Optional output .safetensors path")
    parser.add_argument("--no-strip-prefix", action="store_true", help="Keep original tensor key prefixes")
    parser.add_argument("--force", action="store_true", help="Overwrite cached output if it exists")
    args = parser.parse_args()

    out = convert_gguf_to_safetensors(
        args.gguf_path,
        output_path=args.output,
        strip_prefix=not args.no_strip_prefix,
        force=args.force,
        progress_cb=lambda i, total, name: print(f"[{i}/{total}] {name}", end="\r") if i % 25 == 0 or i == total else None,
    )
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
