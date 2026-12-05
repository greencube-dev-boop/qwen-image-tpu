from dataclasses import dataclass, field
from typing import Any


@dataclass
class ParamSpec:
    name: str
    param_type: type
    default: Any = None
    min_val: float | int | None = None
    max_val: float | int | None = None
    step: float | int | None = None
    clamp: bool = False
    choices: list[Any] | None = None


@dataclass
class ModelSpec:
    id: str
    task_group: str
    source: str
    display_name: str = ""
    params: list[ParamSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.display_name:
            self.display_name = self.id

    def default_params(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params if p.default is not None}


_QWEN_MODELS = [
    "comfy-qwen-2.1-turbo",
    "qwen-2.1-uncensored-q4",
    "qwen-2.1-uncensored-q8",
    "comfy-qwen-2.1-base",
    "qwen-2.1-diffusers",
]

_QWEN_PARAMS = [
    ParamSpec("width", int, default=1024, min_val=512, max_val=2048, step=64, clamp=False),
    ParamSpec("height", int, default=1024, min_val=512, max_val=2048, step=64, clamp=False),
    ParamSpec("steps", int, default=40, min_val=1, max_val=60, clamp=True),
    ParamSpec("true_cfg_scale", float, default=4.0, min_val=1.0, max_val=10.0, step=0.5, clamp=True),
    ParamSpec("seed", int, default=-1, min_val=-1, max_val=2147483647),
    ParamSpec("count", int, default=1, min_val=1, max_val=4, clamp=True),
    ParamSpec("enable_rgba", bool, default=False),
    ParamSpec("hbm_mode", str, default="resident", choices=["resident", "hybrid", "streaming"]),
    ParamSpec("lora", str, default="none", choices=["none", "turbo-8step", "p-q-5step", "p-q-6step", "p-q-8step", "uncensored-omni"]),
    ParamSpec("lora_scale", float, default=1.0, min_val=0.0, max_val=2.0, step=0.05, clamp=True),
]

_SVG_PARAMS = [
    ParamSpec("prompt", str, default="<image> SVG:"),
    ParamSpec("image_size", int, default=1024, choices=[512, 1024, 2048]),
    ParamSpec("temperature", float, default=0.0, min_val=0.0, max_val=1.0, step=0.05, clamp=True),
    ParamSpec("max_new_tokens", int, default=16384, min_val=1024, max_val=32768, step=1024, clamp=True),
]

_ENHANCER_PARAMS_KANDINSKY = [
    ParamSpec("upscale_factor", int, default=2, choices=[1, 2, 4]),
    ParamSpec("creativity", int, default=4, min_val=0, max_val=8, step=1, clamp=True),
]

_ENHANCER_PARAMS_SWIN2SR = [
    ParamSpec("tile_size", int, default=512, min_val=128, max_val=1024, step=64, clamp=True),
]

_ENHANCER_PARAMS_SD_X4 = [
    ParamSpec("prompt", str, default="high resolution detailed photograph"),
    ParamSpec("noise_level", int, default=20, min_val=0, max_val=100, step=5, clamp=True),
    ParamSpec("steps", int, default=25, min_val=5, max_val=75, step=1, clamp=True),
    ParamSpec("guidance_scale", float, default=7.5, min_val=1.0, max_val=15.0, step=0.5, clamp=True),
]


def _build_qwen_spec(model_id: str, source: str, display_name: str, steps_default: int = 40) -> ModelSpec:
    params = [
        ParamSpec(p.name, p.param_type, default=steps_default, min_val=p.min_val, max_val=p.max_val, clamp=p.clamp)
        if p.name == "steps"
        else p
        for p in _QWEN_PARAMS
    ]
    return ModelSpec(id=model_id, task_group="qwen_image", source=source, display_name=display_name, params=params)


def _build_svg_spec(model_id: str, source: str, display_name: str) -> ModelSpec:
    return ModelSpec(id=model_id, task_group="svg", source=source, display_name=display_name, params=list(_SVG_PARAMS))


def _build_enhancer_spec(model_id: str, source: str, display_name: str, params: list[ParamSpec]) -> ModelSpec:
    return ModelSpec(id=model_id, task_group="enhancer", source=source, display_name=display_name, params=params)


_MODEL_SPECS: dict[str, ModelSpec] = {
    "comfy-qwen-2.1-turbo": _build_qwen_spec("comfy-qwen-2.1-turbo", "turbo-bf16", "Comfy-Org/Qwen-Image-2.1 Turbo BF16 (8 steps, TPU v5e-1 verified)", steps_default=8),
    "qwen-2.1-uncensored-q4": _build_qwen_spec("qwen-2.1-uncensored-q4", "hf://abenzerps/Qwen-Image-2.1-Uncensored-GGUF/qwen-image-2.1-turbo-Q4_K_M.gguf", "abenzerps/Qwen-Image-2.1-Uncensored Q4_K_M GGUF (4.4 GB fastest, auto->BF16)", steps_default=8),
    "qwen-2.1-uncensored-q8": _build_qwen_spec("qwen-2.1-uncensored-q8", "hf://abenzerps/Qwen-Image-2.1-Uncensored-GGUF/qwen-image-2.1-turbo-Q8_0.gguf", "abenzerps/Qwen-Image-2.1-Uncensored Q8_0 GGUF (7.7 GB, auto->BF16)", steps_default=8),
    "comfy-qwen-2.1-base": _build_qwen_spec("comfy-qwen-2.1-base", "base-bf16", "Comfy-Org/Qwen-Image-2.1 Base BF16 (~41 GB full model, 40 steps)", steps_default=40),
    "qwen-2.1-diffusers": _build_qwen_spec("qwen-2.1-diffusers", "Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1 Official Diffusers BF16 (sharded)", steps_default=40),
    "baidu-unlimited-svg": _build_svg_spec("baidu-unlimited-svg", "baidu/Unlimited-SVG", "baidu/Unlimited-SVG (2048px MoE Image->SVG, TPU v5e-1 verified)"),
    "dots-mocr-svg": _build_svg_spec("dots-mocr-svg", "dots-studio/dots.mocr-svg", "dots-studio/dots.mocr-svg (3B VLM Image->SVG, MIT)"),
    "kandinsky-imagesr-2.0": _build_enhancer_spec("kandinsky-imagesr-2.0", "kandinskylab/Kandinsky-ImageSR-2.0", "kandinskylab/Kandinsky-ImageSR-2.0 (BF16 Super-Res 1x/2x/4x, TPU v5e-1 verified)", _ENHANCER_PARAMS_KANDINSKY),
    "swin2sr-x4": _build_enhancer_spec("swin2sr-x4", "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr", "caidas/swin2SR RealWorld x4 (~50 MB fastest, TPU v5e-1 verified)", _ENHANCER_PARAMS_SWIN2SR),
    "swin2sr-x2": _build_enhancer_spec("swin2sr-x2", "caidas/swin2SR-classical-sr-x2-64", "caidas/swin2SR Classical x2 (~50 MB fastest, TPU v5e-1 verified)", _ENHANCER_PARAMS_SWIN2SR),
    "sd-x4-upscaler": _build_enhancer_spec("sd-x4-upscaler", "radames/stable-diffusion-x4-upscaler-img2img", "radames/stable-diffusion-x4-upscaler-img2img (x4 prompt-guided, TPU v5e-1 verified)", _ENHANCER_PARAMS_SD_X4),
}

_TAB_MODELS = {
    "image_create": _QWEN_MODELS,
    "image_edit": _QWEN_MODELS,
    "svg_maker": ["baidu-unlimited-svg", "dots-mocr-svg"],
    "enhancer": ["kandinsky-imagesr-2.0", "swin2sr-x4", "swin2sr-x2", "sd-x4-upscaler"],
}


def get_models_for_tab(tab: str) -> list[ModelSpec]:
    model_ids = _TAB_MODELS.get(tab, [])
    return [_MODEL_SPECS[mid] for mid in model_ids]


def get_model_spec(model_id: str, tab: str | None = None) -> ModelSpec:
    if model_id in _MODEL_SPECS:
        return _MODEL_SPECS[model_id]

    if model_id.startswith(("hf://", "https://", "http://")) or model_id.endswith((".gguf", ".safetensors")):
        if tab in ("image_create", "image_edit"):
            task_group = "qwen_image"
        elif tab == "svg_maker":
            task_group = "svg"
        elif tab == "enhancer":
            task_group = "enhancer"
        else:
            task_group = "custom"

        return ModelSpec(
            id=model_id,
            task_group=task_group,
            source=model_id,
            params=_QWEN_PARAMS.copy() if task_group == "qwen_image" else [],
        )

    raise ValueError(f"Unknown model: {model_id}")


def validate_params(model_id: str, params: dict[str, Any]) -> dict[str, Any]:
    spec = get_model_spec(model_id)
    result = {}

    for p in spec.params:
        if p.name not in params:
            if p.default is not None:
                result[p.name] = p.default
            continue

        value = params[p.name]

        if p.param_type == int and isinstance(value, str):
            try:
                value = int(value)
            except ValueError:
                value = p.default

        if p.param_type == float and isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                value = p.default

        if p.min_val is not None and value < p.min_val:
            if p.clamp:
                value = p.min_val
            else:
                raise ValueError(f"{p.name} must be >= {p.min_val}")

        if p.max_val is not None and value > p.max_val:
            if p.clamp:
                value = p.max_val
            else:
                raise ValueError(f"{p.name} must be <= {p.max_val}")

        if p.choices is not None and value not in p.choices:
            if p.clamp:
                value = p.default if p.default in p.choices else p.choices[0]
            else:
                raise ValueError(f"{p.name} must be one of {p.choices}")

        result[p.name] = value

    for k, v in params.items():
        if k not in result:
            result[k] = v
    return result