"""Remote TPU worker executed on Colab v5e-1 VMs.

Lifecycle:
1. Installs model-specific dependencies via `uv` / `pip`.
2. Loads the single assigned model onto TPU (`torch_tpu`).
3. Writes `/content/status/_worker.json` = ready, then polls `/content/inbox/*.json`.
4. Processes image_create, image_edit, svg_maker, or enhancer jobs and writes outputs to `/content/done/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageOps

INBOX_DIR = Path("/content/inbox")
WORK_DIR = Path("/content/work")
DONE_DIR = Path("/content/done")
STATUS_DIR = Path("/content/status")
CANCEL_DIR = Path("/content/cancel")
CACHE_DIR = Path("/content/model_cache")

for _d in (INBOX_DIR, WORK_DIR, DONE_DIR, STATUS_DIR, CANCEL_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def write_worker_state(state: str, model_id: str, detail: str = "", error: str = "") -> None:
    write_json_atomic(
        STATUS_DIR / "_worker.json",
        {"state": state, "model_id": model_id, "detail": detail, "error": error, "ts": time.time()},
    )


def write_job_status(
    job_id: str,
    stage: str,
    progress: float = 0.0,
    detail: str = "",
    output_paths: list[str] | None = None,
    preview_path: str = "",
    error: str = "",
) -> None:
    write_json_atomic(
        STATUS_DIR / f"{job_id}.json",
        {
            "id": job_id,
            "stage": stage,
            "progress": round(float(progress), 1),
            "detail": detail,
            "output_paths": output_paths or [],
            "preview_path": preview_path,
            "error": error,
        },
    )


def _pip_install(pkgs: list[str]) -> None:
    log(f"Installing packages: {' '.join(pkgs)}")
    t0 = time.time()
    cmd = ["uv", "pip", "install", "--system", "-q", *pkgs]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log(f"uv pip install returned {proc.returncode}; stderr={(proc.stderr or '')[-400:]!r}; falling back to pip")
        proc2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"pip install failed ({proc2.returncode}): {(proc2.stderr or proc2.stdout or '')[-800:]}")
    log(f"Packages installed in {time.time() - t0:.1f}s")


def install_model_deps(task_group: str, source: str) -> None:
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "32")
    if task_group == "qwen_image":
        _pip_install(["diffusers>=0.41.0", "accelerate", "safetensors", "gguf>=0.14.0", "peft>=0.13.0", "huggingface_hub>=0.30.0", "sentencepiece", "protobuf"])
    elif task_group == "svg":
        if "dots" in source.lower():
            pkgs = ["transformers>=4.51.3", "qwen-vl-utils", "torchvision", "accelerate", "safetensors", "huggingface_hub>=0.30.0", "resvg-py"]
        else:
            pkgs = ["transformers==4.46.3", "tokenizers==0.20.3", "safetensors", "einops", "addict", "easydict", "accelerate", "huggingface_hub", "resvg-py"]
        _pip_install(pkgs)
    elif task_group == "enhancer":
        if "kandinsky" in source.lower():
            _pip_install([
                "diffusers>=0.41.0",
                "huggingface_hub>=0.30.0",
                "accelerate",
                "safetensors",
                "kandinsky-image-sr @ https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/main/python/kandinsky_image_sr-1.1.1-py3-none-any.whl",
            ])
        else:
            _pip_install(["diffusers>=0.41.0", "transformers>=4.46.0", "accelerate", "safetensors", "huggingface_hub>=0.30.0"])


def enable_tpu_cuda_shim(tpu_device) -> None:
    """Redirect CUDA helpers, autocast, non-contiguous group_norm, and bicubic_aa interpolate onto torch_tpu."""
    import torch
    import torch.nn.functional as F

    torch.cuda.is_available = lambda: True  # type: ignore[assignment]
    torch.cuda.device_count = lambda: 1  # type: ignore[assignment]
    torch.cuda.current_device = lambda: 0  # type: ignore[assignment]
    torch.cuda.is_bf16_supported = lambda *a, **kw: True  # type: ignore[assignment]
    torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
    torch.Tensor.cuda = lambda self, *a, **kw: self.to(tpu_device)  # type: ignore[method-assign]
    torch.nn.Module.cuda = lambda self, *a, **kw: self.to(tpu_device)  # type: ignore[method-assign]

    if not getattr(torch, "_tpu_autocast_patched", False):
        _orig_autocast = torch.amp.autocast

        def _tpu_autocast(device_type="cuda", *args, **kwargs):
            dt = "tpu" if str(device_type).startswith("cuda") else device_type
            return _orig_autocast(dt, *args, **kwargs)

        torch.autocast = _tpu_autocast  # type: ignore[assignment]
        torch.amp.autocast = _tpu_autocast  # type: ignore[assignment]
        torch._tpu_autocast_patched = True  # type: ignore[attr-defined]

    if not getattr(torch, "_tpu_group_norm_patched", False):
        _orig_group_norm = torch.group_norm

        def _safe_group_norm(input, num_groups, weight=None, bias=None, eps=1e-5, cudnn_enabled=True):
            if not input.is_contiguous():
                input = input.contiguous()
            return _orig_group_norm(input, num_groups, weight, bias, eps, cudnn_enabled)

        torch.group_norm = _safe_group_norm  # type: ignore[assignment]
        torch._tpu_group_norm_patched = True  # type: ignore[attr-defined]

    if not getattr(F, "_tpu_interpolate_patched", False):
        _orig_interpolate = F.interpolate

        def _tpu_interpolate(
            input,
            size=None,
            scale_factor=None,
            mode="nearest",
            align_corners=None,
            recompute_scale_factor=None,
            antialias=False,
        ):
            if input.device.type == "tpu" and (antialias or mode == "bicubic"):
                out = _orig_interpolate(
                    input.to("cpu", dtype=torch.float32),
                    size=size,
                    scale_factor=scale_factor,
                    mode=mode,
                    align_corners=align_corners,
                    recompute_scale_factor=recompute_scale_factor,
                    antialias=antialias,
                )
                return out.to(device=input.device, dtype=input.dtype)
            return _orig_interpolate(
                input,
                size=size,
                scale_factor=scale_factor,
                mode=mode,
                align_corners=align_corners,
                recompute_scale_factor=recompute_scale_factor,
                antialias=antialias,
            )

        F.interpolate = _tpu_interpolate  # type: ignore[assignment]
        F._tpu_interpolate_patched = True  # type: ignore[attr-defined]

    if not getattr(F, "_tpu_sdpa_chunked_patched", False):
        _orig_sdpa = F.scaled_dot_product_attention

        def _tpu_sdpa(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=False,
            scale=None,
            enable_gqa=False,
        ):
            # Chunk long self/vision-attention queries on TPU to avoid multi-GB XLA workspace OOM
            if (
                query.device.type == "tpu"
                and attn_mask is None
                and not is_causal
                and (query.shape[-2] > 1024 or key.shape[-2] > 1024)
            ):
                k_rep, v_rep = key, value
                if enable_gqa and k_rep.shape[-3] != query.shape[-3]:
                    rep = query.shape[-3] // k_rep.shape[-3]
                    k_rep = k_rep.repeat_interleave(rep, dim=-3)
                    v_rep = v_rep.repeat_interleave(rep, dim=-3)
                q_len = query.shape[-2]
                chunk = 512
                out_chunks = []
                for start in range(0, q_len, chunk):
                    qc = query[..., start : start + chunk, :]
                    out_chunks.append(
                        _orig_sdpa(qc, k_rep, v_rep, attn_mask=None, dropout_p=dropout_p, is_causal=False, scale=scale)
                    )
                return torch.cat(out_chunks, dim=-2)
            kw: dict = {"attn_mask": attn_mask, "dropout_p": dropout_p, "is_causal": is_causal, "scale": scale}
            if enable_gqa:
                kw["enable_gqa"] = enable_gqa
            return _orig_sdpa(query, key, value, **kw)

        F.scaled_dot_product_attention = _tpu_sdpa  # type: ignore[assignment]
        F._tpu_sdpa_chunked_patched = True  # type: ignore[attr-defined]


def _install_flash_attn_tpu_stub() -> None:
    """Provide pure-PyTorch flash_attn stub after importing transformers (for dots.mocr-svg)."""
    import importlib.machinery
    import types
    import torch
    import torch.nn.functional as F
    import transformers.utils.import_utils as tiu

    tiu.is_flash_attn_2_available = lambda *a, **kw: False  # type: ignore[assignment]
    if hasattr(tiu, "is_flash_attn_3_available"):
        tiu.is_flash_attn_3_available = lambda *a, **kw: False  # type: ignore[assignment]

    if "flash_attn" in sys.modules:
        return
    fa = types.ModuleType("flash_attn")
    fa.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)

    def _sdpa_varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        **kw,
    ):
        outs = []
        scale = softmax_scale or (1.0 / (q.shape[-1] ** 0.5))
        for i in range(len(cu_seqlens_q) - 1):
            qs, qe = int(cu_seqlens_q[i]), int(cu_seqlens_q[i + 1])
            ks, ke = int(cu_seqlens_k[i]), int(cu_seqlens_k[i + 1])
            qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
            oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=scale)
            outs.append(oi.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)

    fa.flash_attn_varlen_func = _sdpa_varlen  # type: ignore[attr-defined]
    fa.flash_attn_func = (  # type: ignore[attr-defined]
        lambda q, k, v, **kw: F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)
    )
    sys.modules["flash_attn"] = fa


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def render_svg_preview(svg_text: str, out_png: Path) -> Path:
    """Render an SVG string to a PNG preview thumbnail for native Tkinter viewing."""
    try:
        import resvg_py  # type: ignore

        png_bytes = resvg_py.svg_to_bytes(svg_string=svg_text, width=1024)
        out_png.write_bytes(png_bytes)
        return out_png
    except Exception:
        img = Image.new("RGB", (512, 512), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        draw.text((24, 24), f"SVG generated ({len(svg_text)} bytes)\nOpen .svg in browser", fill=(40, 40, 40))
        img.save(out_png, format="PNG")
        return out_png


def load_model_runner(task_group: str, model_id: str, source: str, params: dict, stage_cb=None):
    import torch
    import torch_tpu  # noqa: F401

    tpu_device = torch.device("tpu:0")
    log(f"TPU device initialized: {tpu_device}")
    if stage_cb is None:
        stage_cb = lambda st, det="": write_worker_state(st, model_id, detail=det)

    if task_group == "qwen_image":
        sys.path.insert(0, "/content")
        from model_loader import load_pipeline

        pipe = load_pipeline(
            model_source=source,
            hbm_mode=params.get("hbm_mode", "resident"),
            text_encoder_mode=params.get("te_mode", "qint8"),
            lora_source=params.get("lora", "none"),
            lora_scale=float(params.get("lora_scale", 1.0)),
            cache_dir=str(CACHE_DIR),
            stage_cb=lambda st, det: (log(f"[{st}] {det}"), stage_cb(st, det)),
        )
        return {"kind": "qwen_image", "pipe": pipe, "device": tpu_device}

    if task_group == "svg":
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        enable_tpu_cuda_shim(tpu_device)
        if "dots" in source.lower():
            stage_cb("downloading_model", f"Downloading dots.mocr-svg model {source}...")
            log(f"Downloading dots.mocr-svg repo: {source}")
            # Avoid dots in directory name so HF dynamic module imports work cleanly
            model_path = snapshot_download(source, local_dir=str(CACHE_DIR / "dots_mocr_svg"))
            _install_flash_attn_tpu_stub()
            stage_cb("loading_model", "Loading dots.mocr-svg onto TPU...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                attn_implementation="eager",
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).eval().to(tpu_device)
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            return {"kind": "dots_svg", "model": model, "processor": processor, "device": tpu_device, "source": source}

        stage_cb("downloading_model", f"Downloading SVG model {source}...")
        log(f"Downloading SVG repo: {source}")
        model_path = snapshot_download(source)
        stage_cb("loading_model", f"Loading SVG tokenizer & weights onto TPU...")
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        options: dict = {"low_cpu_mem_usage": True}
        weights = list(Path(model_path).glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                if shard.metadata() is None:
                    options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            **options,
        ).eval().to(tpu_device)
        return {"kind": "svg", "model": model, "tokenizer": tokenizer, "device": tpu_device, "source": source}

    if task_group == "enhancer":
        enable_tpu_cuda_shim(tpu_device)
        stage_cb("downloading_model", f"Downloading Enhancer model {source}...")
        log(f"Downloading/loading enhancer: {source}")
        if "kandinsky" in source.lower():
            from kandinsky_image_sr import KandinskyImageSRPipeline  # type: ignore

            pipe = KandinskyImageSRPipeline.from_pretrained(source, dtype=torch.bfloat16)
            stage_cb("loading_model", "Moving Kandinsky-ImageSR-2.0 onto TPU...")
            pipe = pipe.to(tpu_device)
            if hasattr(pipe.transformer, "config") and hasattr(pipe.transformer.config, "baked_visual_modulation"):
                pipe.transformer.config.baked_visual_modulation = False
            return {"kind": "kandinsky_sr", "pipe": pipe, "device": tpu_device}
        if "swin2sr" in source.lower():
            from transformers import AutoImageProcessor, Swin2SRForImageSuperResolution

            processor = AutoImageProcessor.from_pretrained(source)
            model = Swin2SRForImageSuperResolution.from_pretrained(source)
            stage_cb("loading_model", "Moving Swin2SR onto TPU...")
            model = model.eval().to(tpu_device)
            return {"kind": "swin2sr", "processor": processor, "model": model, "device": tpu_device}
        from diffusers import StableDiffusionUpscalePipeline

        pipe = StableDiffusionUpscalePipeline.from_pretrained(source, torch_dtype=torch.bfloat16)
        stage_cb("loading_model", "Moving SD x4 Upscaler onto TPU...")
        pipe = pipe.to(tpu_device)
        return {"kind": "sd_upscale", "pipe": pipe, "device": tpu_device}

    raise ValueError(f"Unsupported task_group: {task_group}")


def run_tpu_self_test(runner: dict) -> None:
    """Verify TPU device execution works cleanly before marking session ready."""
    import torch

    dev = runner["device"]
    t0 = time.time()
    a = torch.ones((64, 64), dtype=torch.bfloat16, device=dev)
    b = (a @ a).float().sum().item()
    if b <= 0:
        raise RuntimeError(f"Unexpected TPU self-test result: {b}")
    log(f"TPU self-test passed (sum={b:.1f}, runner={runner['kind']}) in {time.time() - t0:.2f}s")


def run_job(runner: dict, job: dict) -> tuple[list[str], str]:
    import numpy as np
    import torch

    job_id = job["id"]
    tab = job["tab"]
    params = job.get("params") or {}
    input_files = [
        p if Path(p).exists() else str(WORK_DIR / Path(p).name)
        for p in (job.get("input_files") or [])
    ]

    if runner["kind"] == "qwen_image":
        from model_loader import apply_lora, build_rgba_prompt, configure_pipeline_for_tpu

        pipe = runner["pipe"]
        hbm_mode = params.get("hbm_mode", "resident")
        configure_pipeline_for_tpu(pipe, tpu_device=runner["device"], hbm_mode=hbm_mode, text_encoder_mode="qint8")
        lora = params.get("lora", "none")
        apply_lora(pipe, lora, lora_scale=float(params.get("lora_scale", 1.0)), cache_dir=str(CACHE_DIR))

        prompt = build_rgba_prompt(params.get("prompt", ""), bool(params.get("enable_rgba", False)))
        neg = (params.get("negative_prompt") or "").strip()
        cfg = float(params.get("true_cfg_scale", 4.0))
        if cfg > 1.0 and not neg:
            neg = " "
        seed = int(params.get("seed", -1))
        if seed < 0:
            seed = int(time.time() * 1000) % (2**31 - 1)

        kwargs: dict = {
            "prompt": prompt,
            "negative_prompt": neg if neg else None,
            "true_cfg_scale": cfg,
            "num_inference_steps": int(params.get("steps", 40)),
            "num_images_per_prompt": int(params.get("count", 1)),
            "generator": torch.Generator("cpu").manual_seed(seed),
        }
        w, h = int(params.get("width", 1024)), int(params.get("height", 1024))
        if w > 0 and h > 0:
            kwargs["width"] = w
            kwargs["height"] = h
        if tab == "image_edit" and input_files:
            kwargs["image"] = [Image.open(p) for p in input_files[:10]]

        with torch.inference_mode():
            images = pipe(**kwargs).images

        out_rels = []
        for idx, img in enumerate(images):
            out_file = DONE_DIR / f"{job_id}_{idx}.png"
            img.save(out_file, format="PNG")
            out_rels.append(f"content/done/{out_file.name}")
        return out_rels, out_rels[0]

    if runner["kind"] == "dots_svg":
        if not input_files:
            raise ValueError("SVG Maker requires an input image")
        from qwen_vl_utils import process_vision_info

        model = runner["model"]
        processor = runner["processor"]
        max_tokens = int(params.get("max_new_tokens", 16384))
        temp = float(params.get("temperature", 0.0))

        with Image.open(input_files[0]) as im:
            clean_im = flatten_alpha(ImageOps.exif_transpose(im))
            w, h = clean_im.size
            with TemporaryDirectory() as tmpdir:
                in_path = Path(tmpdir) / "input.png"
                clean_im.save(in_path)
                prompt = params.get("prompt")
                if not prompt or prompt.strip() == "<image> SVG:":
                    prompt = f'Please generate the SVG code based on the image.viewBox="0 0 {w} {h}"'
                messages = [{"role": "user", "content": [{"type": "image", "image": str(in_path)}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                img_ins, vid_ins = process_vision_info(messages)
                inputs = processor(text=[text], images=img_ins, videos=vid_ins, padding=True, return_tensors="pt").to(runner["device"])
                inputs.pop("mm_token_type_ids", None)
                gen_kw: dict = {"max_new_tokens": max_tokens}
                if temp > 0.0:
                    gen_kw.update({"do_sample": True, "temperature": temp})
                with torch.inference_mode():
                    gen_ids = model.generate(**inputs, **gen_kw)
                trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, gen_ids)]
                raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        m = re.search(r"<svg\b.*?</svg>", str(raw), re.DOTALL)
        if not m:
            raise RuntimeError(f"Model output did not contain a complete <svg>...</svg> document (sample={str(raw)[:160]!r})")
        svg_text = m.group()
        ElementTree.fromstring(svg_text)

        svg_path = DONE_DIR / f"{job_id}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        preview_png = DONE_DIR / f"{job_id}_preview.png"
        render_svg_preview(svg_text, preview_png)
        return [f"content/done/{svg_path.name}", f"content/done/{preview_png.name}"], f"content/done/{preview_png.name}"

    if runner["kind"] == "svg":
        if not input_files:
            raise ValueError("SVG Maker requires an input image")
        model = runner["model"]
        tokenizer = runner["tokenizer"]
        temp = float(params.get("temperature", 0.0))
        max_tokens = int(params.get("max_new_tokens", 16384))
        prompt = params.get("prompt") or "<image> SVG:"

        orig_gen = model.generate
        def _gen(*a, **kw):
            kw.pop("temperature", None)
            kw["max_new_tokens"] = max_tokens
            kw["no_repeat_ngram_size"] = 0
            kw["repetition_penalty"] = 1
            if temp > 0.0:
                kw["do_sample"] = True
                kw["temperature"] = temp
            else:
                kw["do_sample"] = False
            return orig_gen(*a, **kw)
        model.generate = _gen

        svg_size = int(params.get("image_size", 1024))
        with TemporaryDirectory() as tmpdir:
            prepared = Path(tmpdir) / "input.png"
            with Image.open(input_files[0]) as im:
                ImageOps.pad(
                    flatten_alpha(ImageOps.exif_transpose(im)),
                    (svg_size, svg_size),
                    method=Image.Resampling.BICUBIC,
                    color=(127, 127, 127),
                ).save(prepared)
            gc.collect()
            with torch.inference_mode():
                raw = model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=str(prepared),
                    output_path=tmpdir,
                    base_size=svg_size,
                    image_size=svg_size,
                    crop_mode=False,
                    eval_mode=True,
                )

        m = re.search(r"<svg\b.*?</svg>", str(raw), re.DOTALL)
        if not m:
            raise RuntimeError("Model output did not contain a complete <svg>...</svg> document")
        svg_text = m.group()
        ElementTree.fromstring(svg_text)

        svg_path = DONE_DIR / f"{job_id}.svg"
        svg_path.write_text(svg_text, encoding="utf-8")
        preview_png = DONE_DIR / f"{job_id}_preview.png"
        render_svg_preview(svg_text, preview_png)
        return [f"content/done/{svg_path.name}", f"content/done/{preview_png.name}"], f"content/done/{preview_png.name}"

    if runner["kind"] == "kandinsky_sr":
        if not input_files:
            raise ValueError("Enhancer requires an input image")
        pipe = runner["pipe"]
        with torch.inference_mode():
            out_img = pipe(
                input_files[0],
                upscale_factor=int(params.get("upscale_factor", 2)),
                creativity=int(params.get("creativity", 4)),
            ).images[0]
        out_file = DONE_DIR / f"{job_id}_sr.png"
        out_img.save(out_file, format="PNG")
        rel = f"content/done/{out_file.name}"
        return [rel], rel

    if runner["kind"] == "swin2sr":
        if not input_files:
            raise ValueError("Enhancer requires an input image")
        img = Image.open(input_files[0]).convert("RGB")
        inputs = runner["processor"](img, return_tensors="pt").to(runner["device"])
        with torch.inference_mode():
            out = runner["model"](**inputs).reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        arr = (np.moveaxis(out, 0, -1) * 255.0).round().astype(np.uint8)
        out_file = DONE_DIR / f"{job_id}_sr.png"
        Image.fromarray(arr).save(out_file, format="PNG")
        rel = f"content/done/{out_file.name}"
        return [rel], rel

    if runner["kind"] == "sd_upscale":
        if not input_files:
            raise ValueError("Enhancer requires an input image")
        img = Image.open(input_files[0]).convert("RGB")
        with torch.inference_mode():
            out_img = runner["pipe"](
                prompt=params.get("prompt", "high resolution detailed photograph"),
                image=img,
                noise_level=int(params.get("noise_level", 20)),
                num_inference_steps=int(params.get("steps", 25)),
                guidance_scale=float(params.get("guidance_scale", 7.5)),
            ).images[0]
        out_file = DONE_DIR / f"{job_id}_sr.png"
        out_img.save(out_file, format="PNG")
        rel = f"content/done/{out_file.name}"
        return [rel], rel

    raise ValueError(f"Unknown runner kind: {runner['kind']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--task-group", required=True)
    parser.add_argument("--params-json", default="{}")
    args = parser.parse_args()

    init_params = json.loads(args.params_json)
    log(f"Worker started: model_id={args.model_id} source={args.source} task_group={args.task_group} python={sys.version.split()[0]}")
    write_worker_state("installing_deps", args.model_id, detail="Installing model dependencies...")
    try:
        install_model_deps(args.task_group, args.source)
        runner = load_model_runner(
            args.task_group,
            args.model_id,
            args.source,
            init_params,
            stage_cb=lambda st, det: write_worker_state(st, args.model_id, detail=det),
        )
        write_worker_state("testing_model", args.model_id, detail="Running TPU v5e-1 warmup self-test...")
        run_tpu_self_test(runner)
        write_worker_state("ready", args.model_id, detail="Model ready on TPU")
        log(f"Session READY for {args.model_id}")
    except Exception as exc:
        log(f"FATAL INIT ERROR: {exc}\n{traceback.format_exc()}")
        write_worker_state("error", args.model_id, detail=str(exc), error=str(exc))
        raise

    while True:
        job_files = sorted(p for p in INBOX_DIR.glob("*.json") if not p.name.startswith("."))
        if not job_files:
            time.sleep(0.5)
            continue
        jf = job_files[0]
        job = json.loads(jf.read_text(encoding="utf-8"))
        jf.unlink(missing_ok=True)
        jid = job["id"]
        if (CANCEL_DIR / jid).exists():
            log(f"Job {jid} cancelled before start")
            write_job_status(jid, "cancelled", detail="Cancelled before start")
            continue
        log(f"Starting job {jid} tab={job.get('tab')} model={job.get('model_id')} inputs={job.get('input_files')}")
        write_worker_state("busy", args.model_id, detail=f"Running {job.get('tab')} {jid[:8]}")
        write_job_status(jid, "running", progress=10.0, detail="Generating on TPU...")
        t_job = time.time()
        try:
            outs, preview = run_job(runner, job)
            if (CANCEL_DIR / jid).exists():
                log(f"Job {jid} cancelled after run")
                write_job_status(jid, "cancelled", detail="Cancelled")
            else:
                log(f"Completed job {jid} in {time.time() - t_job:.1f}s -> {outs}")
                write_job_status(jid, "completed", progress=100.0, detail="Done", output_paths=outs, preview_path=preview)
        except Exception as exc:
            log(f"Job {jid} FAILED: {exc}\n{traceback.format_exc()}")
            write_job_status(jid, "failed", error=str(exc))
        finally:
            gc.collect()
            write_worker_state("ready", args.model_id, detail="Model ready on TPU")


if __name__ == "__main__":
    main()
