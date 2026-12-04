"""Gradio UI for Qwen-Image-2.1 on Google Colab TPU (T2I, Multi-Image Edit, RGBA, GGUF->Safetensors)."""

from __future__ import annotations

import argparse
import gc
import random
import threading
import time
from pathlib import Path

import gradio as gr
from PIL import Image

from gguf_to_safetensors import convert_gguf_to_safetensors
from model_loader import (
    LORA_PRESETS,
    MODEL_PRESETS,
    apply_lora,
    build_rgba_prompt,
    download_source,
    load_pipeline,
)

_STATE_LOCK = threading.Lock()
_STATE = {"pipe": None, "config": None}


def _host_status() -> str:
    mem_gb = "unknown"
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.strip().split()[0]) / (1024 * 1024)
        mem_gb = f"{info.get('MemAvailable', 0):.1f} / {info.get('MemTotal', 0):.1f} GB RAM free"
    except OSError:
        pass
    loaded = _STATE["config"]["model"] if _STATE["config"] else "none"
    return f"Model: {loaded} | Host: {mem_gb}"


def _ensure_pipeline(model_source: str, custom_model: str, hbm_mode: str, te_mode: str, lora_choice: str, custom_lora: str, lora_scale: float, cache_dir: str):
    chosen_model = custom_model.strip() if custom_model.strip() else model_source
    chosen_lora = custom_lora.strip() if custom_lora.strip() else lora_choice
    cfg = {
        "model": chosen_model,
        "hbm_mode": hbm_mode,
        "te_mode": te_mode,
        "lora": chosen_lora,
        "lora_scale": float(lora_scale),
        "cache_dir": cache_dir,
    }
    with _STATE_LOCK:
        cur = _STATE["config"]
        if (
            _STATE["pipe"] is not None
            and cur
            and cur["model"] == cfg["model"]
            and cur["hbm_mode"] == cfg["hbm_mode"]
            and cur["te_mode"] == cfg["te_mode"]
        ):
            if cur["lora"] != cfg["lora"] or cur["lora_scale"] != cfg["lora_scale"]:
                apply_lora(_STATE["pipe"], cfg["lora"], lora_scale=cfg["lora_scale"], cache_dir=cache_dir)
                _STATE["config"] = cfg
            return _STATE["pipe"]

        _STATE["pipe"] = None
        gc.collect()
        pipe = load_pipeline(
            model_source=cfg["model"],
            hbm_mode=cfg["hbm_mode"],
            text_encoder_mode=cfg["te_mode"],
            lora_source=cfg["lora"],
            lora_scale=cfg["lora_scale"],
            cache_dir=cache_dir,
        )
        _STATE["pipe"] = pipe
        _STATE["config"] = cfg
        return pipe


def _run_generation(
    prompt: str,
    negative_prompt: str,
    enable_rgba: bool,
    width: int,
    height: int,
    steps: int,
    true_cfg_scale: float,
    seed: int,
    count: int,
    ref_images: list | None,
    model_source: str,
    custom_model: str,
    hbm_mode: str,
    te_mode: str,
    lora_choice: str,
    custom_lora: str,
    lora_scale: float,
    cache_dir: str,
    output_dir: str,
):
    import torch

    pipe = _ensure_pipeline(model_source, custom_model, hbm_mode, te_mode, lora_choice, custom_lora, lora_scale, cache_dir)
    final_prompt = build_rgba_prompt(prompt, enable_rgba)
    actual_seed = random.randint(0, 2**31 - 1) if seed < 0 else int(seed)
    generator = torch.Generator("cpu").manual_seed(actual_seed)

    # QwenImage21Pipeline requires a non-None negative_prompt whenever true_cfg_scale > 1.0
    neg = negative_prompt.strip() if negative_prompt and negative_prompt.strip() else (" " if true_cfg_scale > 1.0 else None)

    kwargs = {
        "prompt": final_prompt,
        "negative_prompt": neg,
        "true_cfg_scale": float(true_cfg_scale),
        "num_inference_steps": int(steps),
        "num_images_per_prompt": int(count),
        "generator": generator,
    }
    if width > 0 and height > 0:
        kwargs["width"] = int(width)
        kwargs["height"] = int(height)

    if ref_images:
        pil_refs = []
        for item in ref_images[:10]:
            p = item[0] if isinstance(item, (tuple, list)) else item
            if isinstance(p, str):
                pil_refs.append(Image.open(p))
            elif isinstance(p, Image.Image):
                pil_refs.append(p)
        if pil_refs:
            kwargs["image"] = pil_refs

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with torch.inference_mode():
        result = pipe(**kwargs)
    elapsed = time.time() - t0

    saved_paths = []
    stamp = int(time.time())
    for idx, img in enumerate(result.images):
        out_file = out_dir / f"qwen21_{stamp}_{actual_seed}_{idx}.png"
        img.save(out_file, format="PNG")
        saved_paths.append(str(out_file))

    status = f"Done in {elapsed:.1f}s | Seed: {actual_seed} | Saved {len(saved_paths)} PNG(s) | {_host_status()}"
    return saved_paths, status


def _convert_gguf_ui(source: str, cache_dir: str) -> str:
    if not source.strip():
        return "Provide a .gguf path, HF URL, or hf:// reference."
    local_path = download_source(source.strip(), cache_dir=cache_dir)
    if local_path.suffix.lower() != ".gguf":
        return f"File is already non-GGUF: {local_path}"
    out = convert_gguf_to_safetensors(local_path, output_dir=cache_dir)
    return f"Converted to BF16 safetensors: {out}"


def build_ui(default_model: str = "base-bf16", default_hbm: str = "resident", default_te_mode: str = "qint8", cache_dir: str = "/content/model_cache", output_dir: str = "/content/outputs") -> gr.Blocks:
    with gr.Blocks(title="Qwen-Image-2.1 TPU Studio") as demo:
        gr.Markdown("# Qwen-Image-2.1 on Colab TPU (`torch_tpu`)")
        status_box = gr.Textbox(label="Status", value=_host_status(), interactive=False)

        with gr.Accordion("Model, GGUF & TPU Settings", open=True):
            with gr.Row():
                model_preset = gr.Dropdown(choices=list(MODEL_PRESETS.keys()), value=default_model, label="Model Preset")
                custom_model = gr.Textbox(label="Custom Checkpoint (.safetensors or .gguf URL / hf:// / local path)", placeholder="Leave blank to use preset")
                hbm_mode = gr.Dropdown(choices=["resident", "hybrid", "streaming"], value=default_hbm, label="TPU HBM Mode (resident=fastest)")
                te_mode = gr.Dropdown(choices=["qint8", "bf16"], value=default_te_mode, label="Text Encoder CPU Mode (qint8=~2.2s)")
            with gr.Row():
                lora_preset = gr.Dropdown(choices=list(LORA_PRESETS.keys()), value="none", label="LoRA Preset")
                custom_lora = gr.Textbox(label="Custom LoRA (.safetensors URL / path)", placeholder="Optional")
                lora_scale = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="LoRA Scale")
            with gr.Row():
                cache_box = gr.Textbox(value=cache_dir, label="Model Cache Dir")
                out_box = gr.Textbox(value=output_dir, label="Output Dir (set Drive path to persist)")
                load_btn = gr.Button("Load / Switch Model", variant="secondary")

        def _on_load(mp, cm, hm, tm, lp, cl, ls, cd):
            _ensure_pipeline(mp, cm, hm, tm, lp, cl, ls, cd)
            return f"Loaded successfully | {_host_status()}"

        load_btn.click(_on_load, inputs=[model_preset, custom_model, hbm_mode, te_mode, lora_preset, custom_lora, lora_scale, cache_box], outputs=[status_box])

        with gr.Tabs():
            with gr.Tab("Text-to-Image"):
                t2i_prompt = gr.Textbox(label="Prompt", lines=3, placeholder="A capybara wearing a wizard hat, oil painting")
                t2i_neg = gr.Textbox(label="Negative Prompt (used when True CFG > 1)", lines=2)
                with gr.Row():
                    t2i_rgba = gr.Checkbox(label="Native RGBA Transparency", value=False)
                    t2i_w = gr.Slider(512, 2048, value=1024, step=64, label="Width")
                    t2i_h = gr.Slider(512, 2048, value=1024, step=64, label="Height")
                with gr.Row():
                    t2i_steps = gr.Slider(1, 60, value=40, step=1, label="Steps (40 base / 8 turbo)")
                    t2i_cfg = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="True CFG Scale")
                    t2i_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
                    t2i_count = gr.Slider(1, 4, value=1, step=1, label="Batch Count")
                t2i_btn = gr.Button("Generate", variant="primary")
                t2i_gallery = gr.Gallery(label="Generated Images", columns=2, format="png")
                send_btn = gr.Button("Send First Output to Image Edit Tab")

            with gr.Tab("Image Edit (Multi-Reference)"):
                edit_refs = gr.File(label="Reference Images (1-10 images)", file_count="multiple", file_types=["image"])
                edit_preview = gr.Gallery(label="Loaded References", columns=4, height=200)
                edit_prompt = gr.Textbox(label="Edit Instruction", lines=3, placeholder="Move the subject to a snowy mountain top")
                edit_neg = gr.Textbox(label="Negative Prompt", lines=2)
                with gr.Row():
                    edit_rgba = gr.Checkbox(label="Native RGBA Transparency", value=False)
                    edit_w = gr.Slider(0, 2048, value=0, step=64, label="Width (0 = auto from ref)")
                    edit_h = gr.Slider(0, 2048, value=0, step=64, label="Height (0 = auto from ref)")
                with gr.Row():
                    edit_steps = gr.Slider(1, 60, value=40, step=1, label="Steps")
                    edit_cfg = gr.Slider(1.0, 10.0, value=4.0, step=0.5, label="True CFG Scale")
                    edit_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
                edit_btn = gr.Button("Run Edit", variant="primary")
                edit_gallery = gr.Gallery(label="Edited Images", columns=2, format="png")

                edit_refs.change(lambda files: files or [], inputs=[edit_refs], outputs=[edit_preview])

            with gr.Tab("GGUF -> Safetensors Tool"):
                gguf_in = gr.Textbox(label="GGUF Source (.gguf path, HF URL, or hf://...)", placeholder="hf://owner/repo/model-Q4_K_M.gguf")
                gguf_btn = gr.Button("Convert to BF16 Safetensors")
                gguf_out = gr.Textbox(label="Converter Output", interactive=False)
                gguf_btn.click(_convert_gguf_ui, inputs=[gguf_in, cache_box], outputs=[gguf_out])

        t2i_btn.click(
            lambda p, n, r, w, h, s, c, sd, cnt, mp, cm, hm, tm, lp, cl, ls, cd, od: _run_generation(
                p, n, r, w, h, s, c, sd, cnt, None, mp, cm, hm, tm, lp, cl, ls, cd, od
            ),
            inputs=[t2i_prompt, t2i_neg, t2i_rgba, t2i_w, t2i_h, t2i_steps, t2i_cfg, t2i_seed, t2i_count, model_preset, custom_model, hbm_mode, te_mode, lora_preset, custom_lora, lora_scale, cache_box, out_box],
            outputs=[t2i_gallery, status_box],
        )
        send_btn.click(
            lambda gal: [gal[0][0]] if gal else [],
            inputs=[t2i_gallery],
            outputs=[edit_refs],
        )
        edit_btn.click(
            lambda refs, p, n, r, w, h, s, c, sd, mp, cm, hm, tm, lp, cl, ls, cd, od: _run_generation(
                p, n, r, w, h, s, c, sd, 1, refs, mp, cm, hm, tm, lp, cl, ls, cd, od
            ),
            inputs=[edit_refs, edit_prompt, edit_neg, edit_rgba, edit_w, edit_h, edit_steps, edit_cfg, edit_seed, model_preset, custom_model, hbm_mode, te_mode, lora_preset, custom_lora, lora_scale, cache_box, out_box],
            outputs=[edit_gallery, status_box],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Qwen-Image-2.1 TPU Gradio Studio")
    parser.add_argument("--model", default="base-bf16")
    parser.add_argument("--hbm-mode", default="resident", choices=["resident", "hybrid", "streaming"])
    parser.add_argument("--te-mode", default="qint8", choices=["qint8", "bf16"])
    parser.add_argument("--cache-dir", default="/content/model_cache")
    parser.add_argument("--output-dir", default="/content/outputs")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-share", action="store_true")
    args = parser.parse_args()

    demo = build_ui(
        default_model=args.model,
        default_hbm=args.hbm_mode,
        default_te_mode=args.te_mode,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
    )
    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=not args.no_share)


if __name__ == "__main__":
    main()
