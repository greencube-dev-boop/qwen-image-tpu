import io
import json
import tkinter as tk
from pathlib import Path
from PIL import Image


def _make_app(tmp_path):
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

    root = tk.Tk()
    root.withdraw()
    ctrl = StudioController(base_dir=tmp_path, tpu_client=FakeTpuClient(), start_dispatcher=False)
    app = StudioApp(root, ctrl, start_refresh_loop=False)
    return root, ctrl, app


def test_studio_app_has_all_six_tabs_and_dynamic_params(tmp_path):
    root, ctrl, app = _make_app(tmp_path)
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


def test_studio_app_shared_sessions_queue_and_preview_click(tmp_path):
    root, ctrl, app = _make_app(tmp_path)
    try:
        create_panel = app.task_panels["image_create"]
        edit_panel = app.task_panels["image_edit"]

        # Enqueue a creation job and check both create/edit panels show the shared queue
        create_panel.prompt_var.set("mountain sunrise")
        create_panel.on_generate()
        app.refresh_now()

        assert len(create_panel.queue_tree.get_children()) == 1
        assert len(edit_panel.queue_tree.get_children()) == 1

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
