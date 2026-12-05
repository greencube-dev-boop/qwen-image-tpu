from pathlib import Path
import types

import pytest


def test_parse_model_source_handles_presets_hf_urls_and_local_paths():
    from model_loader import parse_model_source

    kind, info = parse_model_source("base-bf16")
    assert kind == "hf"
    assert info == ("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_bf16.safetensors")

    kind, info = parse_model_source(
        "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/blob/main/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors"
    )
    assert kind == "hf"
    assert info == ("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_turbo_bf16.safetensors")

    kind, info = parse_model_source("hf://abenzerps/Qwen-Image-2.1-Uncensored-GGUF/qwen-image-2.1-UC-Q4_K_M.gguf")
    assert kind == "hf"
    assert info == ("abenzerps/Qwen-Image-2.1-Uncensored-GGUF", "qwen-image-2.1-UC-Q4_K_M.gguf")

    kind, info = parse_model_source("https://example.com/weights/custom.gguf")
    assert kind == "url"
    assert info == "https://example.com/weights/custom.gguf"

    kind, info = parse_model_source("/tmp/local_model.safetensors")
    assert kind == "local"
    assert info == "/tmp/local_model.safetensors"


def test_resolve_checkpoint_auto_converts_gguf(tmp_path, monkeypatch):
    import model_loader as ml

    gguf_path = tmp_path / "custom.gguf"
    gguf_path.write_bytes(b"GGUF")
    expected_st = tmp_path / "converted" / "custom.bf16.safetensors"
    calls = []

    def fake_convert(src, output_dir=None, **_kwargs):
        calls.append((Path(src), Path(output_dir)))
        expected_st.parent.mkdir(parents=True, exist_ok=True)
        expected_st.write_bytes(b"ST")
        return expected_st

    monkeypatch.setattr(ml, "convert_gguf_to_safetensors", fake_convert)

    resolved = ml.resolve_checkpoint(str(gguf_path), cache_dir=tmp_path / "converted")
    assert resolved == expected_st
    assert len(calls) == 1

    st_path = tmp_path / "already.safetensors"
    st_path.write_bytes(b"ST")
    assert ml.resolve_checkpoint(str(st_path), cache_dir=tmp_path / "converted") == st_path
    assert len(calls) == 1


def test_build_rgba_prompt_is_idempotent():
    from model_loader import build_rgba_prompt

    assert build_rgba_prompt("a cat", enable_rgba=False) == "a cat"
    out = build_rgba_prompt("a cat", enable_rgba=True)
    assert "RGBA image with transparency" in out
    assert "background is transparent" in out
    assert build_rgba_prompt(out, enable_rgba=True) == out


def test_compute_pin_block_count():
    from model_loader import compute_pin_block_count

    assert compute_pin_block_count("streaming", 32) == 0
    assert compute_pin_block_count("hybrid", 32) == 16
    assert compute_pin_block_count("resident", 32) == 32
    with pytest.raises(ValueError):
        compute_pin_block_count("invalid", 32)


def test_configure_pipeline_for_tpu_wraps_prompt_embeds_and_streams_blocks():
    from model_loader import configure_pipeline_for_tpu

    class FakeTensor:
        def __init__(self, data, device="cpu"):
            self.data = data
            self.device = device

        def to(self, device):
            return FakeTensor(self.data, str(device))

    class FakeModule:
        def __init__(self, name):
            self.name = name
            self.device = "cpu"
            self.pre_hooks = []
            self.post_hooks = []
            self.moves = []

        def to(self, device):
            self.device = str(device)
            self.moves.append(self.device)
            return self

        def register_forward_pre_hook(self, fn):
            self.pre_hooks.append(fn)
            return types.SimpleNamespace(remove=lambda: self.pre_hooks.remove(fn))

        def register_forward_hook(self, fn):
            self.post_hooks.append(fn)
            return types.SimpleNamespace(remove=lambda: self.post_hooks.remove(fn))

    class FakeTransformer(FakeModule):
        def __init__(self, n_blocks=4):
            super().__init__("transformer")
            self.img_in = FakeModule("img_in")
            self.transformer_blocks = [FakeModule(f"block_{i}") for i in range(n_blocks)]

        def named_children(self):
            return [("img_in", self.img_in), ("transformer_blocks", self.transformer_blocks)]

    class FakePipe:
        def __init__(self):
            self.text_encoder = FakeModule("text_encoder")
            self.vae = FakeModule("vae")
            self.transformer = FakeTransformer(n_blocks=4)

        def _get_qwen_prompt_embeds(self, prompt=None, image=None, device=None):
            # Must receive cpu device while text_encoder stays on cpu
            assert str(device) == "cpu"
            return FakeTensor("pe", "cpu"), FakeTensor("pem", "cpu"), FakeTensor("ipm", "cpu")

    pipe = FakePipe()
    configure_pipeline_for_tpu(pipe, tpu_device="tpu:0", hbm_mode="hybrid")

    assert pipe.text_encoder.device == "cpu"
    assert pipe.vae.device == "tpu:0"
    assert pipe.transformer.img_in.device == "tpu:0"
    # Hybrid on 4 blocks pins 2 blocks and hooks 2 blocks
    assert pipe.transformer.transformer_blocks[0].device == "tpu:0"
    assert pipe.transformer.transformer_blocks[1].device == "tpu:0"
    assert pipe.transformer.transformer_blocks[2].device == "cpu"
    assert len(pipe.transformer.transformer_blocks[2].pre_hooks) == 1
    assert len(pipe.transformer.transformer_blocks[2].post_hooks) == 1

    # Wrapped _get_qwen_prompt_embeds runs on cpu and outputs tensors moved to tpu:0
    pe, pem, ipm = pipe._get_qwen_prompt_embeds("hello", device="tpu:0")
    assert pe.device == "tpu:0"
    assert pem.device == "tpu:0"
    assert ipm.device == "tpu:0"


def test_resident_mode_pins_all_blocks_and_runs_vae_on_cpu():
    from model_loader import configure_pipeline_for_tpu

    class FakeLatentDist:
        def __init__(self, device):
            self.parameters = FakeTensor("p", device)
            self.mean = FakeTensor("m", device)
            self.std = FakeTensor("s", device)
            self.logvar = None
            self.var = None

    class FakeTensor:
        def __init__(self, data, device="cpu"):
            self.data = data
            self.device = str(device)

        def to(self, device=None, dtype=None):
            return FakeTensor(self.data, str(device or self.device))

    class FakeModule:
        def __init__(self):
            self.device = "cpu"

        def to(self, device=None, dtype=None):
            if device is not None:
                self.device = str(device)
            return self

        def register_forward_pre_hook(self, fn):
            return types.SimpleNamespace(remove=lambda: None)

        def register_forward_hook(self, fn):
            return types.SimpleNamespace(remove=lambda: None)

    class FakeVAE(FakeModule):
        def encode(self, x):
            assert x.device == "cpu"
            return types.SimpleNamespace(latent_dist=FakeLatentDist("cpu"))

        def decode(self, z):
            assert z.device == "cpu"
            return types.SimpleNamespace(sample=FakeTensor("img", "cpu"))

    class FakeTransformer(FakeModule):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = [FakeModule(), FakeModule()]

        def named_children(self):
            return [("transformer_blocks", self.transformer_blocks)]

    class FakePipe:
        def __init__(self):
            self.text_encoder = FakeModule()
            self.vae = FakeVAE()
            self.transformer = FakeTransformer()

        def _get_qwen_prompt_embeds(self, prompt=None, image=None, device=None):
            return FakeTensor("pe", "cpu"), None, None

    pipe = FakePipe()
    configure_pipeline_for_tpu(pipe, tpu_device="tpu:0", hbm_mode="resident", text_encoder_mode="bf16")

    assert all(b.device == "tpu:0" for b in pipe.transformer.transformer_blocks)
    assert pipe.vae.device == "cpu"
    enc_out = pipe.vae.encode(FakeTensor("img_in", "tpu:0"))
    assert enc_out.latent_dist.parameters.device == "tpu:0"
    assert enc_out.latent_dist.mean.device == "tpu:0"
    dec_out = pipe.vae.decode(FakeTensor("latents", "tpu:0"))
    assert dec_out.sample.device == "cpu"


def test_prefetch_ignore_patterns_keeps_transformer_config_json():
    import fnmatch
    from model_loader import _prefetch_ignore_patterns

    pats = _prefetch_ignore_patterns(is_hf_repo_dir=False)
    assert not any(fnmatch.fnmatch("transformer/config.json", p) for p in pats)
    assert any(fnmatch.fnmatch("transformer/diffusion_pytorch_model.safetensors", p) for p in pats)
