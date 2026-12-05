"""Model resolution, GGUF auto-conversion, and TPU (torch_tpu) pipeline setup."""

from __future__ import annotations

import contextlib
import gc
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "32")

from gguf_to_safetensors import convert_gguf_to_safetensors

BASE_DIFFUSERS_REPO = "Qwen/Qwen-Image-2.1"

MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "base-bf16": ("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_bf16.safetensors"),
    "turbo-bf16": ("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors"),
}

LORA_PRESETS: dict[str, tuple[str, str]] = {
    "none": ("", ""),
    "turbo-8step": ("Comfy-Org/Qwen-Image-2.1", "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors"),
    "p-q-5step": ("Comfy-Org/Qwen-Image-2.1", "loras/p_q_image_2.1_5_steps_v0.1_comfyui_bf16.safetensors"),
    "p-q-6step": ("Comfy-Org/Qwen-Image-2.1", "loras/p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors"),
    "p-q-8step": ("Comfy-Org/Qwen-Image-2.1", "loras/p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors"),
    "uncensored-omni": ("chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1", "chatrlabs-omni-lora-v0.1-bf16.safetensors"),
}

_HF_URL_RE = re.compile(r"^https?://huggingface\.co/([^/]+/[^/]+)/(?:blob|resolve)/[^/]+/(.+)$")
_RGBA_MARKER = "RGBA image with transparency"


@contextlib.contextmanager
def cpu_bf16_via_fp32():
    """Run CPU bfloat16 ops in float32 to avoid ~1500x slower scalar BF16 emulation on x86 CPUs."""
    import torch
    import torch.nn.functional as F

    orig_linear = F.linear
    orig_matmul = torch.matmul
    orig_bmm = torch.bmm
    orig_sdpa = F.scaled_dot_product_attention

    def _fast_linear(input, weight, bias=None):
        if input.device.type == "cpu" and (input.dtype == torch.bfloat16 or weight.dtype == torch.bfloat16):
            return orig_linear(
                input.float(),
                weight.float(),
                bias.float() if bias is not None else None,
            ).to(input.dtype)
        return orig_linear(input, weight, bias)

    def _fast_matmul(a, b, *args, **kwargs):
        if a.device.type == "cpu" and (a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16):
            return orig_matmul(a.float(), b.float(), *args, **kwargs).to(a.dtype)
        return orig_matmul(a, b, *args, **kwargs)

    def _fast_bmm(a, b, *args, **kwargs):
        if a.device.type == "cpu" and (a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16):
            return orig_bmm(a.float(), b.float(), *args, **kwargs).to(a.dtype)
        return orig_bmm(a, b, *args, **kwargs)

    def _fast_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if q.device.type == "cpu" and q.dtype == torch.bfloat16:
            mask = attn_mask.float() if (attn_mask is not None and attn_mask.is_floating_point()) else attn_mask
            return orig_sdpa(
                q.float(),
                k.float(),
                v.float(),
                attn_mask=mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            ).to(q.dtype)
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)

    F.linear = _fast_linear
    torch.matmul = _fast_matmul
    torch.bmm = _fast_bmm
    F.scaled_dot_product_attention = _fast_sdpa
    try:
        yield
    finally:
        F.linear = orig_linear
        torch.matmul = orig_matmul
        torch.bmm = orig_bmm
        F.scaled_dot_product_attention = orig_sdpa


def build_rgba_prompt(prompt: str, enable_rgba: bool) -> str:
    """Wrap prompt with Qwen-Image-2.1's native RGBA transparency template when requested."""
    if not enable_rgba or _RGBA_MARKER in prompt:
        return prompt
    cleaned = prompt.strip().rstrip(".")
    return (
        f"This is an RGBA image with transparency. {cleaned}. "
        "The image has alpha channel and the background is transparent."
    )


def parse_model_source(source: str, presets: dict[str, tuple[str, str]] | None = None) -> tuple[str, Any]:
    """Classify a model/LoRA reference into ('hf', (repo_id, filename)), ('url', url), or ('local', path)."""
    src = source.strip()
    preset_map = presets if presets is not None else MODEL_PRESETS
    if src in preset_map:
        return "hf", preset_map[src]
    if src.startswith("hf://"):
        rest = src[len("hf://") :]
        parts = rest.split("/", 2)
        if len(parts) < 3:
            raise ValueError(f"Expected hf://<owner>/<repo>/<file>, got {source!r}")
        return "hf", (f"{parts[0]}/{parts[1]}", parts[2])
    m = _HF_URL_RE.match(src)
    if m:
        return "hf", (m.group(1), m.group(2))
    if src.startswith(("http://", "https://")):
        return "url", src
    return "local", src


def _download_url(url: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = Path(url.split("?", 1)[0]).name or "model.bin"
    dest = cache_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def download_source(
    source: str,
    cache_dir: str | Path = "/content/model_cache",
    presets: dict[str, tuple[str, str]] | None = None,
) -> Path:
    """Download an HF/HTTP model or LoRA source to local disk (no-op for local files)."""
    kind, info = parse_model_source(source, presets=presets)
    cache = Path(cache_dir)
    if kind == "local":
        p = Path(info)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    if kind == "url":
        return _download_url(info, cache)
    from huggingface_hub import hf_hub_download

    repo_id, filename = info
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(cache / repo_id.replace("/", "__"))))


def resolve_checkpoint(
    source: str,
    cache_dir: str | Path = "/content/model_cache",
    progress_cb=None,
    stage_cb=None,
) -> Path:
    """Resolve a checkpoint from preset/URL/path and auto-convert `.gguf` to `.safetensors`."""
    if stage_cb:
        stage_cb("downloading_model", f"Downloading checkpoint: {source}")
    local_path = download_source(source, cache_dir=cache_dir)
    if local_path.suffix.lower() == ".gguf":
        if stage_cb:
            stage_cb("converting_model", f"Converting GGUF -> BF16 Safetensors: {local_path.name}")
        return convert_gguf_to_safetensors(local_path, output_dir=cache_dir, progress_cb=progress_cb)
    return local_path


def compute_pin_block_count(hbm_mode: str, num_blocks: int) -> int:
    """Return how many DiT blocks stay pinned in TPU HBM for the selected memory mode."""
    if hbm_mode == "streaming":
        return 0
    if hbm_mode == "hybrid":
        return num_blocks // 2
    if hbm_mode == "resident":
        return num_blocks
    raise ValueError(f"Unknown hbm_mode {hbm_mode!r}; expected 'streaming', 'hybrid', or 'resident'")


def get_tpu_device():
    """Initialize torch_tpu and return the primary TPU device (or CUDA device if running on GPU)."""
    import torch

    try:
        import torch_tpu  # noqa: F401

        return torch.device("tpu:0")
    except ImportError:
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        raise RuntimeError("torch_tpu (TPU) or CUDA GPU is required")


def _clear_block_hooks(transformer) -> None:
    for handle in getattr(transformer, "_tpu_stream_hooks", []):
        handle.remove()
    transformer._tpu_stream_hooks = []


def _attach_cpu_vae(pipe, target_device: Any, target_dtype: Any = None) -> None:
    """Run VAE encode/decode on CPU float32 (0 HBM) and move encoded latents back to target_device."""
    try:
        import torch

        fp32, bf16 = torch.float32, torch.bfloat16
    except ImportError:
        fp32, bf16 = "float32", "bfloat16"

    dtype = target_dtype or getattr(pipe.transformer, "dtype", bf16)
    vae = pipe.vae
    if getattr(vae, "_tpu_vae_wrapped", False):
        vae._tpu_target_device = target_device
        vae._tpu_target_dtype = dtype
        return

    vae.to("cpu", dtype=fp32)
    orig_encode = vae.encode
    orig_decode = vae.decode

    def _move_tensor(t):
        return t.to(device=getattr(vae, "_tpu_target_device", target_device), dtype=getattr(vae, "_tpu_target_dtype", dtype))

    def _encode_cpu(x, *args, **kwargs):
        out = orig_encode(x.to("cpu", dtype=fp32), *args, **kwargs)
        if hasattr(out, "latent_dist"):
            ld = out.latent_dist
            for attr in ("parameters", "mean", "std", "logvar", "var"):
                if hasattr(ld, attr) and getattr(ld, attr) is not None:
                    setattr(ld, attr, _move_tensor(getattr(ld, attr)))
        elif hasattr(out, "latents"):
            out.latents = _move_tensor(out.latents)
        elif isinstance(out, tuple):
            out = tuple(_move_tensor(t) if hasattr(t, "to") else t for t in out)
        return out

    def _decode_cpu(z, *args, **kwargs):
        return orig_decode(z.to("cpu", dtype=fp32), *args, **kwargs)

    vae.encode = _encode_cpu
    vae.decode = _decode_cpu
    vae._tpu_target_device = target_device
    vae._tpu_target_dtype = dtype
    vae._tpu_vae_wrapped = True


def quantize_text_encoder_qint8(text_encoder) -> None:
    """Layer-by-layer dynamic int8 quantization on CPU (~2.2s encode instead of >600s scalar BF16)."""
    import torch
    import torch.nn as nn

    if getattr(text_encoder, "_is_qint8_quantized", False):
        return
    if hasattr(text_encoder, "lm_head"):
        text_encoder.lm_head = nn.Identity()

    model = getattr(text_encoder, "model", text_encoder)
    lm = getattr(model, "language_model", model)
    for attr in ("embed_tokens", "norm", "rotary_emb"):
        mod = getattr(lm, attr, None)
        if mod is not None:
            mod.to(dtype=torch.float32)
    layers = getattr(lm, "layers", [])
    for i in range(len(layers)):
        layers[i] = torch.ao.quantization.quantize_dynamic(
            layers[i].to(dtype=torch.float32), {nn.Linear}, dtype=torch.qint8
        )
        if (i + 1) % 12 == 0:
            gc.collect()
    vis = getattr(model, "visual", None)
    if vis is not None:
        model.visual = torch.ao.quantization.quantize_dynamic(
            vis.to(dtype=torch.float32), {nn.Linear}, dtype=torch.qint8
        )
    text_encoder._is_qint8_quantized = True
    gc.collect()


def configure_pipeline_for_tpu(
    pipe,
    tpu_device: Any,
    hbm_mode: str = "resident",
    text_encoder_mode: str = "qint8",
) -> Any:
    """Place text_encoder on CPU (qint8 or fp32-compute), stage VAE, and pin/stream DiT blocks."""
    pipe.text_encoder.to("cpu")
    try:
        import torch
        import torch.nn as nn

        if hasattr(pipe.text_encoder, "lm_head") and not isinstance(pipe.text_encoder.lm_head, nn.Identity):
            pipe.text_encoder.lm_head = nn.Identity()
        if text_encoder_mode == "qint8" and hasattr(getattr(pipe.text_encoder, "model", pipe.text_encoder), "language_model"):
            quantize_text_encoder_qint8(pipe.text_encoder)
    except ImportError:
        pass

    if hbm_mode == "resident" and hasattr(pipe.vae, "encode") and hasattr(pipe.vae, "decode"):
        _attach_cpu_vae(pipe, tpu_device)
    else:
        pipe.vae.to(tpu_device)

    transformer = pipe.transformer
    _clear_block_hooks(transformer)

    blocks = list(getattr(transformer, "transformer_blocks", []))
    pin_count = compute_pin_block_count(hbm_mode, len(blocks))

    for child_name, child in transformer.named_children():
        if child_name == "transformer_blocks":
            continue
        child.to(tpu_device)

    hooks = []
    for idx, block in enumerate(blocks):
        if idx < pin_count:
            block.to(tpu_device)
            continue
        block.to("cpu")

        def _pre(_mod, _args, dev=tpu_device):
            _mod.to(dev)

        def _post(_mod, _args, _out):
            _mod.to("cpu")

        hooks.append(block.register_forward_pre_hook(_pre))
        hooks.append(block.register_forward_hook(_post))

    transformer._tpu_stream_hooks = hooks

    if not getattr(pipe, "_tpu_prompt_wrapped", False):
        orig_get_embeds = pipe._get_qwen_prompt_embeds

        def _cpu_then_tpu(prompt=None, image=None, device=None):
            target = getattr(pipe, "_tpu_target_device", tpu_device)
            try:
                import torch

                target_dtype = getattr(pipe.transformer, "dtype", torch.bfloat16)
                if getattr(pipe.text_encoder, "_is_qint8_quantized", False):
                    pe, pem, ipm = orig_get_embeds(prompt=prompt, image=image, device="cpu")
                else:
                    with cpu_bf16_via_fp32():
                        pe, pem, ipm = orig_get_embeds(prompt=prompt, image=image, device="cpu")
                return (
                    pe.to(device=target, dtype=target_dtype) if pe is not None else None,
                    pem.to(target) if pem is not None else None,
                    ipm.to(target) if ipm is not None else None,
                )
            except ImportError:
                pe, pem, ipm = orig_get_embeds(prompt=prompt, image=image, device="cpu")
                return (
                    pe.to(target) if pe is not None else None,
                    pem.to(target) if pem is not None else None,
                    ipm.to(target) if ipm is not None else None,
                )

        pipe._get_qwen_prompt_embeds = _cpu_then_tpu
        pipe._tpu_prompt_wrapped = True

    pipe._tpu_target_device = tpu_device

    # Ensure DiffusionPipeline._execution_device always returns tpu_device even with text_encoder on CPU
    if isinstance(getattr(type(pipe), "_execution_device", None), property):
        base_cls = type(pipe)
        if not getattr(base_cls, "_is_tpu_subclass", False):
            class _TPUPipeline(base_cls):
                _is_tpu_subclass = True

                @property
                def _execution_device(self):
                    return self._tpu_target_device

            pipe.__class__ = _TPUPipeline

    gc.collect()
    return pipe


def _prefetch_ignore_patterns(is_hf_repo_dir: bool) -> list[str]:
    if is_hf_repo_dir:
        return ["*.gguf"]
    return ["transformer/*.safetensors", "transformer/*.bin", "transformer/*.pt", "*.gguf"]


def load_pipeline(
    model_source: str = "base-bf16",
    hbm_mode: str = "resident",
    text_encoder_mode: str = "qint8",
    lora_source: str = "none",
    lora_scale: float = 1.0,
    cache_dir: str | Path = "/content/model_cache",
    base_repo: str = BASE_DIFFUSERS_REPO,
    progress_cb=None,
    stage_cb=None,
):
    """Load Qwen-Image-2.1 (safetensors or auto-converted GGUF) onto Colab TPU or GPU."""
    import torch
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel

    tpu_device = get_tpu_device()
    is_hf_repo_dir = (
        model_source.strip().count("/") == 1
        and not model_source.strip().startswith(("hf://", "http://", "https://", "/"))
        and not model_source.strip().endswith((".safetensors", ".gguf"))
        and model_source.strip() not in MODEL_PRESETS
    )

    # Pre-fetch shared base_repo assets (text encoder + VAE + tokenizer) once in parallel via Xet
    local_base_dir: str | Path = base_repo
    try:
        from huggingface_hub import snapshot_download

        ignore = _prefetch_ignore_patterns(is_hf_repo_dir)
        if stage_cb:
            stage_cb("downloading_model", f"Prefetching {base_repo} assets via HF Xet high-speed transfer...")
        local_base_dir = snapshot_download(
            repo_id=base_repo,
            ignore_patterns=ignore,
            max_workers=8,
        )
    except Exception:
        local_base_dir = base_repo

    # Quantize text_encoder before loading DiT to keep peak host RAM well below 47 GB
    preloaded_kwargs: dict[str, Any] = {}
    if text_encoder_mode == "qint8":
        if stage_cb:
            stage_cb("downloading_model", f"Loading & quantizing text encoder ({base_repo})...")
        te_pipe = QwenImage21Pipeline.from_pretrained(
            str(local_base_dir),
            transformer=None,
            vae=None,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        quantize_text_encoder_qint8(te_pipe.text_encoder)
        preloaded_kwargs["text_encoder"] = te_pipe.text_encoder
        preloaded_kwargs["processor"] = te_pipe.processor
        del te_pipe
        gc.collect()

    if is_hf_repo_dir:
        if stage_cb:
            stage_cb("downloading_model", f"Downloading Hugging Face repo {model_source.strip()}...")
        pipe = QwenImage21Pipeline.from_pretrained(
            model_source.strip(),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            **preloaded_kwargs,
        )
    else:
        ckpt_path = resolve_checkpoint(model_source, cache_dir=cache_dir, progress_cb=progress_cb, stage_cb=stage_cb)
        if stage_cb:
            stage_cb("loading_model", f"Loading transformer weights ({ckpt_path.name})...")
        transformer = QwenImage21Transformer2DModel.from_single_file(
            str(ckpt_path),
            config=str(local_base_dir),
            subfolder="transformer",
            dtype=torch.bfloat16,
        )
        gc.collect()
        if stage_cb:
            stage_cb("loading_model", "Assembling Qwen-Image-2.1 pipeline for TPU...")
        pipe = QwenImage21Pipeline.from_pretrained(
            str(local_base_dir),
            transformer=transformer,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            **preloaded_kwargs,
        )
    if stage_cb:
        stage_cb("loading_model", f"Transferring DiT blocks to TPU ({hbm_mode})...")
    configure_pipeline_for_tpu(
        pipe,
        tpu_device=tpu_device,
        hbm_mode=hbm_mode,
        text_encoder_mode=text_encoder_mode,
    )

    if lora_source and lora_source.strip().lower() != "none":
        if stage_cb:
            stage_cb("downloading_model", f"Downloading & applying LoRA ({lora_source})...")
        apply_lora(pipe, lora_source=lora_source, lora_scale=lora_scale, cache_dir=cache_dir)

    return pipe


def apply_lora(
    pipe,
    lora_source: str,
    lora_scale: float = 1.0,
    cache_dir: str | Path = "/content/model_cache",
) -> None:
    """Load or unload a LoRA weight file on an active pipeline."""
    if hasattr(pipe, "unload_lora_weights"):
        try:
            pipe.unload_lora_weights()
        except Exception:
            pass
    if not lora_source or lora_source.strip().lower() == "none":
        return
    lora_path = download_source(lora_source, cache_dir=cache_dir, presets=LORA_PRESETS)
    pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
    if hasattr(pipe, "set_adapters"):
        try:
            pipe.set_adapters(["default_0"], adapter_weights=[lora_scale])
        except Exception:
            pass
