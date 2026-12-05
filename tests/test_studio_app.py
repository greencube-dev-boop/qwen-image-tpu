import io
import json
import tkinter as tk
from pathlib import Path
import pytest
from PIL import Image


@pytest.fixture(scope="module")
def tk_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


def _make_app(tk_root, tmp_path):
    from controller import StudioController
    from studio_app import StudioApp

    class FakeTpuClient:
        def __init__(self):
            self.started = []
            self.stopped = []

        def list_accounts(self):
            return [
                {"email": "a1@gmail.com", "has_token": True},
                {"email": "a2@gmail.com", "has_token": True},
            ]

        def provision_tpu(self, account, session_name):
            self.started.append((account, session_name))
            return True, "Session READY."

        def stop_session(self, account, session_name):
            self.stopped.append((account, session_name))
            return True, "Stopped"

        def connect_contents(self, account, session_name):
            return None

        def exec_python(self, account, session_name, script_path, timeout=180):
            return 0, "WORKER_STARTED"

        def check_usage(self, account):
            return True, "TPU v5e-1 available"

    win = tk.Toplevel(tk_root)
    win.withdraw()
    ctrl = StudioController(base_dir=tmp_path, tpu_client=FakeTpuClient(), start_dispatcher=False)
    app = StudioApp(win, ctrl, start_refresh_loop=False)
    return win, ctrl, app


def test_studio_app_has_all_six_tabs_and_dynamic_params(tk_root, tmp_path):
    root, ctrl, app = _make_app(tk_root, tmp_path)
    try:
        tab_titles = [app.notebook.tab(tid, "text") for tid in app.notebook.tabs()]
        assert tab_titles == [
            "Image Creation",
            "Image Edit",
            "SVG Maker",
            "Enhancer",
            "Account Manager",
            "Settings",
        ]

        # Dynamic params swap cleanly when Enhancer model changes
        enh = app.task_panels["enhancer"]
        assert "upscale_factor" in enh.param_vars
        assert "creativity" in enh.param_vars

        enh.select_model("sd-x4-upscaler")
        assert "noise_level" in enh.param_vars
        assert "creativity" not in enh.param_vars
    finally:
        ctrl.shutdown()
        root.destroy()


def test_studio_app_shared_sessions_queue_and_preview_click(tk_root, tmp_path):
    root, ctrl, app = _make_app(tk_root, tmp_path)
    try:
        create_panel = app.task_panels["image_create"]
        edit_panel = app.task_panels["image_edit"]

        # Enqueue a creation job and check both create/edit panels show the shared queue
        create_panel.prompt_var.set("mountain sunrise")
        create_panel.on_generate()

        # Enqueue an SVG Maker job and verify SVG Maker queue tree displays it!
        svg_panel = app.task_panels["svg_maker"]
        svg_panel.on_generate()
        app.refresh_now()

        assert len(create_panel.queue_tree.get_children()) == 1
        assert len(edit_panel.queue_tree.get_children()) == 1
        assert len(svg_panel.queue_tree.get_children()) == 1

        # Create a real completed output image and verify clicking it renders preview cleanly
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (64, 64), color=(120, 180, 220)).save(img_path)
        jobs = ctrl.job_queue.list_jobs()
        ctrl.job_queue.complete_job(jobs[0].id, [str(img_path)], preview_path=str(img_path))
        app.refresh_now()

        children = create_panel.gallery_tree.get_children()
        assert len(children) == 1
        create_panel.gallery_tree.selection_set(children[0])
        create_panel.on_gallery_select(None)
        assert create_panel._current_preview_path == str(img_path)
    finally:
        ctrl.shutdown()
        root.destroy()


def test_account_manager_shows_stage_running_task_unavailable_and_closes_on_exit(tk_root, tmp_path):
    root, ctrl, app = _make_app(tk_root, tmp_path)
    fake_client = ctrl.tpu_client
    ctrl.refresh_accounts()
    ctrl.mark_account_unavailable("a2@gmail.com", "412 quota exceeded")

    ctrl.session_pool.start_loading(
        "a1@gmail.com",
        "tpustudio_1",
        "qwen-2.1-uncensored-q4",
        "qwen_image",
        state="converting_model",
        detail="Converting GGUF -> Safetensors",
    )
    app.refresh_now()

    a1_vals = app.account_panel.tree.item("a1@gmail.com", "values")
    a2_vals = app.account_panel.tree.item("a2@gmail.com", "values")
    assert any("Converting" in str(v) for v in a1_vals)
    assert any("Unavailable" in str(v) or "412" in str(v) for v in a2_vals)

    # Mark ready and claim a queued job -> Account Manager shows running task
    ctrl.session_pool.mark_ready("a1@gmail.com")
    j = ctrl.submit_job("image_create", "qwen-2.1-uncensored-q4", {"prompt": "neon phoenix"})
    ctrl.job_queue.claim_next_job(ctrl.session_pool)
    app.refresh_now()

    a1_busy_vals = app.account_panel.tree.item("a1@gmail.com", "values")
    assert any("neon phoenix" in str(v) for v in a1_busy_vals)

    # Closing app must close all active TPU sessions
    app._on_close()
    assert any(acct == "a1@gmail.com" for acct, _ in fake_client.stopped)
