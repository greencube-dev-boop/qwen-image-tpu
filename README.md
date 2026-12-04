# Qwen-Image-2.1 on Google Colab TPU

Run [`Comfy-Org/Qwen-Image-2.1`](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) (and custom `.safetensors` or `.gguf` checkpoints) on **free Google Colab TPU (`v5e1`, 15.75 GiB HBM + 47 GB RAM)** using PyTorch's native `torch_tpu` backend, `diffusers`, and a Gradio UI.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/greencube-dev-boop/qwen-image-tpu/blob/main/Qwen_Image_2_1_TPU.ipynb)

## Capabilities

- **Full-capacity `QwenImage21Pipeline`**: Text-to-Image (up to 2K), Multi-Image Editing (up to 10 reference images), Native RGBA Transparency, Base & Turbo checkpoints, and LoRAs.
- **Free Colab `v5e1` optimization**: Layer-by-layer dynamic `qint8` CPU `Qwen3-VL-8B` text encoding (`~2.2s` encode, `~29.5 GB` host RAM free) + CPU-`fp32` VAE staging (`0 GiB` HBM contention) + `resident` DiT on TPU `15.75 GiB` HBM (with `hybrid` / `streaming` fallbacks).
- **Measured TPU `v5e1` vs GPU `T4` (free Colab, `512×512`, 4 steps, RGBA)**:
  - **TPU `v5e1` (`resident` DiT + `qint8` TE + CPU VAE)**: **`29.5s`** cold / **`21.4s`** warm end-to-end (`6.6s` DiT+VAE only); **`91.8s`** at `1024×1024` (8 steps).
  - **GPU `T4` (`12.7 GB` RAM + `15 GB` VRAM, sequential offload)**: **`295.1s`** (~14× slower end-to-end).
- **Multi-model & GGUF support**: Accepts presets (`base-bf16`, `turbo-bf16`), Hugging Face URLs / `hf://` specs, or local `.safetensors` / `.gguf` files. Any `.gguf` checkpoint is streamed tensor-by-tensor and converted to cached BF16 `.safetensors` via [`gguf_to_safetensors.py`](gguf_to_safetensors.py).
- **Gradio UI**: Public `*.gradio.live` app with Text-to-Image, Multi-Image Edit (+ Send to Edit), Native RGBA toggle, LoRA controls, and GGUF converter tab.

## Quick Start (Colab)

Open [`Qwen_Image_2_1_TPU.ipynb`](Qwen_Image_2_1_TPU.ipynb) with runtime type **TPU v5e-1** (or run manually):

```bash
git clone https://github.com/greencube-dev-boop/qwen-image-tpu.git
cd qwen-image-tpu
pip install -q -r requirements.txt
python app.py --model base-bf16 --hbm-mode resident --te-mode qint8
```

## Standalone GGUF -> Safetensors CLI

```bash
python gguf_to_safetensors.py path/to/model-Q4_K_M.gguf
```
