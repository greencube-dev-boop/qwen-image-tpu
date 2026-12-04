"""Application controller managing TPU sessions, shared job queue, settings, and downloads."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from catalog import ModelSpec, get_model_spec, validate_params
from session_queue import JobItem, JobQueue, SessionInfo, SessionPool
from tpu_client import ColabTpuClient


WORKER_SCRIPTS = ("remote_worker.py", "model_loader.py", "gguf_to_safetensors.py")


@dataclass
class StudioSettings:
    output_dir: str
    auto_start_on_generate: bool = False
    max_active_sessions: int = 3
    default_hbm_mode: str = "resident"
    default_te_mode: str = "qint8"
    disabled_accounts: list[str] = field(default_factory=list)


class SettingsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self, default_output_dir: str) -> StudioSettings:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                return StudioSettings(
                    output_dir=str(raw.get("output_dir") or default_output_dir),
                    auto_start_on_generate=bool(raw.get("auto_start_on_generate", False)),
                    max_active_sessions=max(1, int(raw.get("max_active_sessions", 3))),
                    default_hbm_mode=str(raw.get("default_hbm_mode") or "resident"),
                    default_te_mode=str(raw.get("default_te_mode") or "qint8"),
                    disabled_accounts=list(raw.get("disabled_accounts") or []),
                )
            except Exception:
                pass
        return StudioSettings(output_dir=default_output_dir)

    def save(self, settings: StudioSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


class StudioController:
    """Coordinates Colab TPU v5e1 accounts, model sessions, queue dispatch, and output downloads."""

    def __init__(
        self,
        base_dir: str | Path,
        tpu_client: Any = None,
        start_dispatcher: bool = True,
        poll_interval: float = 0.6,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.settings_store = SettingsStore(self.base_dir / "tpu_studio_settings.json")
        self.settings = self.settings_store.load(str(self.base_dir / "outputs"))
        self.tpu_client = tpu_client or ColabTpuClient()
        self.session_pool = SessionPool()
        self.job_queue = JobQueue(self.base_dir / "tpu_studio_jobs.json")
        self.job_queue.recover_interrupted()

        self.accounts: list[dict[str, Any]] = []
        self._contents: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._poll_interval = poll_interval
        self._dispatcher_thread: Optional[threading.Thread] = None

        if start_dispatcher:
            self._dispatcher_thread = threading.Thread(target=self._run_loop, daemon=True)
            self._dispatcher_thread.start()

    # ------------------------------------------------------------------
    # Account Management (TPU-only)
    # ------------------------------------------------------------------

    def refresh_accounts(self) -> list[dict[str, Any]]:
        prev_quota = {a["email"]: a.get("quota_text", "") for a in self.accounts}
        disabled = set(self.settings.disabled_accounts)
        listed = self.tpu_client.list_accounts()
        with self._lock:
            self.accounts = [
                {
                    "email": item["email"],
                    "has_token": bool(item.get("has_token", False)),
                    "enabled": item["email"] not in disabled,
                    "quota_text": prev_quota.get(item["email"], ""),
                }
                for item in listed
            ]
            return list(self.accounts)

    def toggle_account(self, email: str) -> bool:
        disabled = set(self.settings.disabled_accounts)
        if email in disabled:
            disabled.remove(email)
            enabled = True
        else:
            disabled.add(email)
            enabled = False
        self.update_settings(disabled_accounts=sorted(disabled))
        with self._lock:
            for a in self.accounts:
                if a["email"] == email:
                    a["enabled"] = enabled
        return enabled

    def add_account(self, email: str) -> None:
        self.tpu_client.add_account(email)

    def remove_account(self, email: str) -> tuple[bool, str]:
        if self.session_pool.get(email) is not None:
            self.stop_session(email)
        ok, msg = self.tpu_client.remove_account(email)
        self.refresh_accounts()
        return ok, msg

    def check_tpu_quota(self, email: str) -> tuple[bool, str]:
        ok, msg = self.tpu_client.check_usage(email)
        summary = " ".join(line.strip() for line in (msg or "").splitlines() if line.strip())[:120]
        with self._lock:
            for a in self.accounts:
                if a["email"] == email:
                    a["quota_text"] = summary or ("OK" if ok else "Error")
        return ok, msg

    # ------------------------------------------------------------------
    # TPU Session Lifecycle
    # ------------------------------------------------------------------

    def _pick_available_account(self, preferred_account: Optional[str] = None) -> str:
        with self._lock:
            if not self.accounts:
                self.refresh_accounts()
            active_sessions = [
                s for s in self.session_pool.list_sessions()
                if s.state in ("loading", "ready", "busy")
            ]
            if len(active_sessions) >= self.settings.max_active_sessions:
                raise RuntimeError(
                    f"Max active TPU sessions ({self.settings.max_active_sessions}) reached. Stop one in Account Manager first."
                )
            busy_accounts = {s.account for s in active_sessions}
            if preferred_account:
                if preferred_account in busy_accounts:
                    raise RuntimeError(f"Account {preferred_account} already has an active session.")
                return preferred_account
            for acct in self.accounts:
                if acct.get("has_token") and acct.get("enabled", True) and acct["email"] not in busy_accounts:
                    return acct["email"]
        raise RuntimeError("No idle authenticated Colab accounts available.")

    def _resolve_model(self, model_id: str, tab: str) -> ModelSpec:
        try:
            return get_model_spec(model_id, tab=tab)
        except (KeyError, ValueError):
            # Support ad-hoc custom HuggingFace repo ID or local/URL path entered by user
            group = {"svg_maker": "svg", "enhancer": "enhancer"}.get(tab, "qwen_image")
            return ModelSpec(id=model_id, task_group=group, source=model_id, display_name=model_id)

    def start_session(
        self,
        model_id: str,
        tab: str = "image_create",
        account: Optional[str] = None,
        init_params: Optional[dict[str, Any]] = None,
        blocking: bool = False,
    ) -> str:
        spec = self._resolve_model(model_id, tab)
        chosen = self._pick_available_account(account)
        session_name = f"tpustudio_{len(self.session_pool.list_sessions()) + 1}_{int(time.time()) % 10000}"
        self.session_pool.start_loading(chosen, session_name, spec.id, spec.task_group)

        merged_init = {
            "hbm_mode": self.settings.default_hbm_mode,
            "te_mode": self.settings.default_te_mode,
        }
        if init_params:
            merged_init.update(init_params)

        def _boot() -> None:
            ok, msg = self.tpu_client.provision_tpu(chosen, session_name)
            if not ok:
                self.session_pool.mark_error(chosen, msg)
                return

            contents = self.tpu_client.connect_contents(chosen, session_name)
            with self._lock:
                self._contents[chosen] = contents

            if contents is not None:
                code_root = Path(__file__).resolve().parent
                for fname in WORKER_SCRIPTS:
                    src = code_root / fname
                    if src.exists():
                        contents.put_text(f"content/{fname}", src.read_text(encoding="utf-8"))

            launcher_code = (
                "import json, subprocess, sys\n"
                f"cmd = [sys.executable, '/content/remote_worker.py', "
                f"'--model-id', {json.dumps(spec.id)}, "
                f"'--source', {json.dumps(spec.source)}, "
                f"'--task-group', {json.dumps(spec.task_group)}, "
                f"'--params-json', {json.dumps(json.dumps(merged_init))}]\n"
                "log = open('/content/worker.log', 'w', encoding='utf-8')\n"
                "subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
                "print('WORKER_STARTED')\n"
            )
            launcher_path = self.base_dir / f"_launch_{chosen.replace('@', '_')}.py"
            launcher_path.write_text(launcher_code, encoding="utf-8")
            try:
                rc, out = self.tpu_client.exec_python(chosen, session_name, str(launcher_path), timeout=120)
            finally:
                launcher_path.unlink(missing_ok=True)

            if rc != 0:
                self.session_pool.mark_error(chosen, f"Failed launching worker: {out}")
                return

            if contents is None:
                self.session_pool.mark_ready(chosen)
            else:
                self._poll_session_state(chosen)

        if blocking:
            _boot()
        else:
            threading.Thread(target=_boot, daemon=True).start()
        return chosen

    def _poll_session_state(self, account: str) -> None:
        sess = self.session_pool.get(account)
        if sess is None or sess.state not in ("loading", "ready", "busy"):
            return
        contents = self._contents.get(account)
        if contents is None:
            return
        if not contents.exists("content/status/_worker.json"):
            return
        try:
            data = json.loads(contents.get_text("content/status/_worker.json"))
        except Exception:
            return
        state = data.get("state")
        if state == "ready" and sess.state == "loading":
            self.session_pool.mark_ready(account)
        elif state == "error":
            self.session_pool.mark_error(account, data.get("error") or "Worker initialization error")

    def stop_session(self, account: str) -> tuple[bool, str]:
        sess = self.session_pool.get(account)
        ok, msg = (True, "Stopped")
        if sess is not None:
            ok, msg = self.tpu_client.stop_session(account, sess.session_name)
            if sess.job_id:
                self.job_queue.fail_job(sess.job_id, "Session stopped by user", pool=self.session_pool)
        self.session_pool.remove(account)
        with self._lock:
            self._contents.pop(account, None)
        return ok, msg

    # ------------------------------------------------------------------
    # Jobs, Dispatch & Output Downloads
    # ------------------------------------------------------------------

    def submit_job(
        self,
        tab: str,
        model_id: str,
        params: dict[str, Any],
        input_files: Optional[list[str]] = None,
        preferred_account: Optional[str] = None,
    ) -> JobItem:
        clean_params = dict(params)
        try:
            clean_params.update(validate_params(model_id, params))
        except (KeyError, ValueError):
            pass

        spec = self._resolve_model(model_id, tab)
        if self.settings.auto_start_on_generate:
            matching = [
                s for s in self.session_pool.list_sessions(model_id=spec.id)
                if s.state in ("loading", "ready", "busy")
                and (not preferred_account or s.account == preferred_account)
            ]
            if not matching:
                try:
                    self.start_session(spec.id, tab=tab, account=preferred_account, init_params=clean_params, blocking=False)
                except RuntimeError:
                    pass

        return self.job_queue.enqueue(
            tab=tab,
            model_id=spec.id,
            params=clean_params,
            input_files=list(input_files or []),
            preferred_account=preferred_account,
        )

    def cancel_job(self, job_id: str) -> Optional[JobItem]:
        job = self.job_queue.get(job_id)
        if job and job.assigned_account:
            contents = self._contents.get(job.assigned_account)
            if contents is not None:
                contents.put_text(f"content/cancel/{job_id}", "cancel")
        return self.job_queue.cancel_job(job_id, pool=self.session_pool)

    def dispatch_once(self) -> bool:
        claimed = self.job_queue.claim_next_job(self.session_pool)
        if claimed is None:
            return False
        job, sess = claimed
        contents = self._contents.get(sess.account)
        if contents is None:
            self.job_queue.fail_job(job.id, "Session connection missing", pool=self.session_pool)
            return False

        remote_inputs: list[str] = []
        for idx, local_path in enumerate(job.input_files):
            src = Path(local_path)
            if not src.exists():
                self.job_queue.fail_job(job.id, f"Missing input file: {local_path}", pool=self.session_pool)
                return False
            remote_rel = f"content/work/{job.id}_{idx}_{src.name}"
            contents.put_bytes(remote_rel, src.read_bytes())
            remote_inputs.append(f"/{remote_rel}")

        payload = {
            "id": job.id,
            "tab": job.tab,
            "model_id": job.model_id,
            "params": job.params,
            "input_files": remote_inputs,
        }
        contents.put_text(f"content/inbox/{job.id}.json", json.dumps(payload))
        return True

    def poll_active_jobs_once(self) -> None:
        for sess in self.session_pool.list_sessions():
            if sess.state == "loading":
                self._poll_session_state(sess.account)

        for job in self.job_queue.list_jobs():
            if job.status != "running" or not job.assigned_account:
                continue
            contents = self._contents.get(job.assigned_account)
            if contents is None:
                continue
            status_rel = f"content/status/{job.id}.json"
            if not contents.exists(status_rel):
                continue
            try:
                data = json.loads(contents.get_text(status_rel))
            except Exception:
                continue

            stage = data.get("stage", "")
            if stage == "running":
                self.job_queue.update_progress(
                    job.id,
                    "running",
                    progress=data.get("progress"),
                    detail=data.get("detail", ""),
                )
            elif stage == "completed":
                tab_out = Path(self.settings.output_dir) / job.tab
                tab_out.mkdir(parents=True, exist_ok=True)
                local_outputs: list[str] = []
                remote_to_local: dict[str, str] = {}
                for remote_rel in data.get("output_paths", []):
                    raw = contents.get_bytes(remote_rel)
                    local_file = tab_out / f"{job.id}_{Path(remote_rel).name}"
                    local_file.write_bytes(raw)
                    local_str = str(local_file)
                    local_outputs.append(local_str)
                    remote_to_local[remote_rel] = local_str

                remote_preview = data.get("preview_path", "")
                local_preview = remote_to_local.get(remote_preview, "")
                if not local_preview and remote_preview and contents.exists(remote_preview):
                    pf = tab_out / f"{job.id}_{Path(remote_preview).name}"
                    pf.write_bytes(contents.get_bytes(remote_preview))
                    local_preview = str(pf)
                if not local_preview and local_outputs:
                    local_preview = local_outputs[0]

                self.job_queue.complete_job(job.id, local_outputs, pool=self.session_pool, preview_path=local_preview)
            elif stage == "failed":
                self.job_queue.fail_job(job.id, data.get("error") or "Generation failed", pool=self.session_pool)
            elif stage == "cancelled":
                self.job_queue.cancel_job(job.id, pool=self.session_pool)

    def list_generated(self, tab: Optional[str] = None) -> list[JobItem]:
        jobs = [j for j in self.job_queue.list_jobs(tab=tab) if j.status == "completed" and j.output_paths]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    def update_settings(self, **kwargs: Any) -> StudioSettings:
        for key, value in kwargs.items():
            if hasattr(self.settings, key):
                setattr(self.settings, key, value)
        self.settings_store.save(self.settings)
        return self.settings

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_active_jobs_once()
                self.dispatch_once()
            except Exception:
                pass
            self._stop_event.wait(self._poll_interval)

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._dispatcher_thread is not None and self._dispatcher_thread.is_alive():
            self._dispatcher_thread.join(timeout=2.0)
