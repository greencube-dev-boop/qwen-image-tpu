import json
from pathlib import Path
import time


def test_controller_starts_session_submits_job_and_downloads_output(tmp_path):
    from controller import StudioController

    class FakeContents:
        def __init__(self):
            self.files = {}

        def put_text(self, path, text):
            self.files[path] = text.encode("utf-8")

        def put_bytes(self, path, raw):
            self.files[path] = raw

        def get_text(self, path):
            return self.files[path].decode("utf-8")

        def get_bytes(self, path):
            return self.files[path]

        def exists(self, path):
            return path in self.files

    contents = FakeContents()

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
            return contents

        def exec_python(self, account, session_name, script_text, timeout=180):
            # Simulate remote worker becoming ready immediately
            contents.put_text("content/status/_worker.json", json.dumps({"state": "ready", "model_id": "comfy-qwen-2.1-turbo"}))
            return 0, "WORKER_STARTED"

    fake_client = FakeTpuClient()
    ctrl = StudioController(base_dir=tmp_path, tpu_client=fake_client, start_dispatcher=False)
    ctrl.refresh_accounts()
    assert len(ctrl.accounts) == 2

    # Start session for turbo model -> picks first available account a1@gmail.com
    acct = ctrl.start_session("comfy-qwen-2.1-turbo", tab="image_create", blocking=True)
    assert acct == "a1@gmail.com"
    assert ctrl.session_pool.get("a1@gmail.com").state == "ready"

    # Submit generation job
    job = ctrl.submit_job(
        tab="image_create",
        model_id="comfy-qwen-2.1-turbo",
        params={"prompt": "a red panda", "steps": 8, "width": 512, "height": 512},
        preferred_account="a1@gmail.com",
    )
    assert job.status == "queued"

    # Simulate remote job completion
    contents.put_bytes("content/done/out.png", b"FAKEPNG")
    contents.put_text(
        f"content/status/{job.id}.json",
        json.dumps({
            "id": job.id,
            "stage": "completed",
            "progress": 100.0,
            "output_paths": ["content/done/out.png"],
            "preview_path": "content/done/out.png",
        }),
    )

    # Run one dispatch + poll cycle
    ctrl.dispatch_once()
    ctrl.poll_active_jobs_once()

    done_job = ctrl.job_queue.get(job.id)
    assert done_job.status == "completed"
    assert len(done_job.output_paths) == 1
    assert Path(done_job.output_paths[0]).exists()
    assert Path(done_job.output_paths[0]).read_bytes() == b"FAKEPNG"

    # Account Manager cancel/stop active session
    ctrl.stop_session("a1@gmail.com")
    assert ctrl.session_pool.get("a1@gmail.com") is None
    assert len(fake_client.stopped) == 1


def test_controller_persists_settings_and_auto_starts_when_enabled(tmp_path):
    from controller import StudioController

    class FakeTpuClient:
        def __init__(self):
            self.started = []

        def list_accounts(self):
            return [{"email": "a1@gmail.com", "has_token": True}]

        def provision_tpu(self, account, session_name):
            self.started.append(account)
            return True, "Session READY."

        def stop_session(self, account, session_name):
            return True, "Stopped"

        def connect_contents(self, account, session_name):
            return None

        def exec_python(self, account, session_name, script_text, timeout=180):
            return 0, "OK"

    out_dir = tmp_path / "custom_outputs"
    ctrl1 = StudioController(base_dir=tmp_path, tpu_client=FakeTpuClient(), start_dispatcher=False)
    ctrl1.update_settings(output_dir=str(out_dir), auto_start_on_generate=True, max_active_sessions=2)

    ctrl2 = StudioController(base_dir=tmp_path, tpu_client=FakeTpuClient(), start_dispatcher=False)
    assert ctrl2.settings.output_dir == str(out_dir)
    assert ctrl2.settings.auto_start_on_generate is True
    assert ctrl2.settings.max_active_sessions == 2


def test_controller_failover_marks_unavailable_and_mirrors_colab_stages_and_shutdown(tmp_path):
    from controller import StudioController

    class FakeContents:
        def __init__(self):
            self.files = {}

        def put_text(self, path, text):
            self.files[path] = text.encode("utf-8")

        def put_bytes(self, path, raw):
            self.files[path] = raw

        def get_text(self, path):
            return self.files[path].decode("utf-8")

        def get_bytes(self, path):
            return self.files[path]

        def exists(self, path):
            return path in self.files

    contents = FakeContents()

    class FailoverTpuClient:
        def __init__(self):
            self.provision_attempts = []
            self.stopped = []

        def list_accounts(self):
            return [
                {"email": "bad@gmail.com", "has_token": True},
                {"email": "good@gmail.com", "has_token": True},
            ]

        def provision_tpu(self, account, session_name):
            self.provision_attempts.append(account)
            if account == "bad@gmail.com":
                return False, "412 Allocation refused: quota limit"
            return True, "Session READY."

        def stop_session(self, account, session_name):
            self.stopped.append((account, session_name))
            return True, "Stopped"

        def connect_contents(self, account, session_name):
            return contents

        def exec_python(self, account, session_name, script_path, timeout=180):
            contents.put_text(
                "content/status/_worker.json",
                json.dumps({"state": "installing_deps", "model_id": "qwen-2.1-uncensored-q4", "detail": "Running uv pip install"}),
            )
            contents.put_text("content/worker.log", "[REMOTE] Starting uv pip install\n")
            return 0, "WORKER_STARTED"

    client = FailoverTpuClient()
    ctrl = StudioController(base_dir=tmp_path, tpu_client=client, start_dispatcher=False)
    ctrl.refresh_accounts()

    # First account fails -> marked unavailable for the round -> tries good@gmail.com!
    chosen = ctrl.start_session("qwen-2.1-uncensored-q4", tab="image_create", blocking=True)
    assert chosen == "good@gmail.com"
    assert client.provision_attempts == ["bad@gmail.com", "good@gmail.com"]

    bad_entry = next(a for a in ctrl.accounts if a["email"] == "bad@gmail.com")
    assert bad_entry["unavailable"] is True
    assert "412" in bad_entry["unavailable_reason"]

    # Track granular stage transitions & Colab log mirroring
    assert ctrl.session_pool.get("good@gmail.com").state == "installing_deps"
    for st, det in (
        ("downloading_model", "Downloading GGUF Q4_K_M"),
        ("converting_model", "Converting GGUF -> Safetensors"),
        ("testing_model", "Running TPU v5e1 sanity check"),
        ("ready", "Model ready on TPU"),
    ):
        contents.put_text(
            "content/status/_worker.json",
            json.dumps({"state": st, "model_id": "qwen-2.1-uncensored-q4", "detail": det}),
        )
        ctrl.poll_active_jobs_once()
        assert ctrl.session_pool.get("good@gmail.com").state == st
        assert ctrl.session_pool.get("good@gmail.com").detail == det

    # Colab logs mirrored locally into debug log
    contents.put_text("content/worker.log", "[REMOTE] Starting uv pip install\n[REMOTE] Model ready on tpu:0\n")
    ctrl.poll_active_jobs_once()
    debug_text = ctrl.log_path.read_text(encoding="utf-8")
    assert "[COLAB good@gmail.com" in debug_text
    assert "[REMOTE] Model ready on tpu:0" in debug_text

    # Shutdown closes ALL open TPU sessions!
    ctrl.shutdown()
    assert any(acct == "good@gmail.com" for acct, _ in client.stopped)
    assert len(ctrl.session_pool.list_sessions()) == 0


def test_concurrent_start_sessions_never_collide_on_same_account(tmp_path):
    import threading
    from controller import StudioController

    seen_calls = []
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=3.0)

    class SlowTpuClient:
        def list_accounts(self):
            return [
                {"email": "u1@gmail.com", "has_token": True},
                {"email": "u2@gmail.com", "has_token": True},
            ]

        def provision_tpu(self, account, session_name):
            with lock:
                seen_calls.append(account)
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            return True, "Session READY."

        def stop_session(self, account, session_name):
            return True, "Stopped"

        def connect_contents(self, account, session_name):
            return None

        def exec_python(self, account, session_name, script_path, timeout=180):
            return 0, "OK"

    ctrl = StudioController(base_dir=tmp_path, tpu_client=SlowTpuClient(), start_dispatcher=False)
    ctrl.refresh_accounts()
    try:
        t1 = threading.Thread(target=ctrl.start_session, args=("swin2sr-x4", "enhancer"), kwargs={"blocking": True})
        t2 = threading.Thread(target=ctrl.start_session, args=("swin2sr-x2", "enhancer"), kwargs={"blocking": True})
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert sorted(seen_calls) == ["u1@gmail.com", "u2@gmail.com"]
    finally:
        ctrl.shutdown(close_sessions=False)


def test_dispatch_once_reconnects_or_releases_session_on_upload_http_404(tmp_path):
    import urllib.error
    from controller import StudioController

    class FlakyContents:
        def __init__(self, fail_first=True):
            self.fail_first = fail_first
            self.files = {}

        def exists(self, path):
            return path in self.files

        def ensure_dir(self, path):
            self.files[path] = b"<DIR>"

        def put_bytes(self, path, raw):
            if self.fail_first:
                self.fail_first = False
                raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
            self.files[path] = raw

        def put_text(self, path, text):
            self.files[path] = text.encode("utf-8")

        def get_text(self, path):
            return self.files[path].decode("utf-8")

    class Client:
        def list_accounts(self):
            return [{"email": "a1@gmail.com", "has_token": True}]

        def provision_tpu(self, account, session_name):
            return True, "Session READY."

        def stop_session(self, account, session_name):
            return True, "Stopped"

        def connect_contents(self, account, session_name):
            return FlakyContents(fail_first=False)

        def exec_python(self, account, session_name, script_path, timeout=180):
            return 0, "WORKER_STARTED"

    img = tmp_path / "img.png"
    img.write_bytes(b"PNG")
    ctrl = StudioController(base_dir=tmp_path, tpu_client=Client(), start_dispatcher=False)
    try:
        ctrl.start_session("kandinsky-imagesr-2.0", tab="enhancer", blocking=True)
        ctrl.session_pool.mark_ready("a1@gmail.com")
        # Replace with a flaky client that fails on first upload, reconnect must recover cleanly!
        ctrl._contents["a1@gmail.com"] = FlakyContents(fail_first=True)
        job = ctrl.submit_job("enhancer", "kandinsky-imagesr-2.0", {"upscale_factor": 2}, input_files=[str(img)])
        assert ctrl.dispatch_once() is True
        assert ctrl.job_queue.get(job.id).status == "running"
    finally:
        ctrl.shutdown(close_sessions=False)
