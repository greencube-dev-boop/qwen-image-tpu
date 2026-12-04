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
