import pytest


def test_catalog_lists_expected_models_per_tab():
    from catalog import get_models_for_tab

    create_ids = [m.id for m in get_models_for_tab("image_create")]
    edit_ids = [m.id for m in get_models_for_tab("image_edit")]
    svg_ids = [m.id for m in get_models_for_tab("svg_maker")]
    enh_ids = [m.id for m in get_models_for_tab("enhancer")]

    # Create and Edit share the Qwen-Image-2.1 model family (including Uncensored)
    assert create_ids == edit_ids
    assert "comfy-qwen-2.1-base" in create_ids
    assert "comfy-qwen-2.1-turbo" in create_ids
    assert any("uncensored" in mid for mid in create_ids)

    assert "baidu-unlimited-svg" in svg_ids
    assert "dots-mocr-svg" in svg_ids

    assert "kandinsky-imagesr-2.0" in enh_ids
    assert "swin2sr-x4" in enh_ids


def test_model_spec_exposes_model_specific_params_and_defaults():
    from catalog import get_model_spec

    qwen_base = get_model_spec("comfy-qwen-2.1-base")
    assert qwen_base.task_group == "qwen_image"
    assert qwen_base.default_params()["steps"] == 40
    assert "enable_rgba" in {p.name for p in qwen_base.params}

    qwen_turbo = get_model_spec("comfy-qwen-2.1-turbo")
    assert qwen_turbo.default_params()["steps"] == 8

    svg = get_model_spec("baidu-unlimited-svg")
    svg_names = {p.name for p in svg.params}
    assert {"temperature", "max_new_tokens", "prompt"}.issubset(svg_names)
    assert svg.default_params()["temperature"] == 0.0

    sr = get_model_spec("kandinsky-imagesr-2.0")
    sr_names = {p.name for p in sr.params}
    assert {"upscale_factor", "creativity"}.issubset(sr_names)
    assert sr.default_params()["upscale_factor"] == 2
    assert sr.default_params()["creativity"] == 4


def test_validate_params_clamps_and_resolves_custom_gguf_model():
    from catalog import get_model_spec, validate_params

    cleaned = validate_params("kandinsky-imagesr-2.0", {"upscale_factor": "4", "creativity": 99})
    assert cleaned["upscale_factor"] == 4
    assert cleaned["creativity"] == 8

    custom = get_model_spec("hf://abenzerps/Qwen-Image-2.1-Uncensored-GGUF/qwen-image-2.1-turbo-Q4_K_M.gguf", tab="image_create")
    assert custom.task_group == "qwen_image"
    assert custom.source.endswith(".gguf")

    with pytest.raises(ValueError):
        validate_params("comfy-qwen-2.1-base", {"width": 99999})
