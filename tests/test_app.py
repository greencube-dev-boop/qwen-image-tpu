def test_gradio_ui_builds_cleanly():
    from app import build_ui

    demo = build_ui(default_model="base-bf16", default_hbm="streaming")
    assert demo is not None
