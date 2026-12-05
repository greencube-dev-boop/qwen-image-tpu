"""Application controller managing TPU sessions, shared job queue, settings, and downloads."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from catalog import ModelSpec, get_model_spec, validate_params
from session_queue import JobItem, JobQueue, SessionInfo, SessionPool
from tpu_client import ColabTpuClient


WORKER_SCRIPTS = ("remote_worker.py", "model_loader.py", "gguf_to_safetensors.py")
SETUP_STATES = {
    "loading",
    "session_loading",
    "provisioning",
    "installing_deps",
    "downloading_model",
    "converting_model",
    "loading_model",
    "testing_model",
}
ACTIVE_STATES = SETUP_STATES | {"ready", "busy"}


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
        self.log_path = self.base_dir / "logs" / "tpu_studio_debug.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger, self._log_handler = self._setup_logger(self.log_path)
        self.logger.info("StudioController initialized (base_dir=%s)", self.base_dir)

        self.settings_store = SettingsStore(self.base_dir / "tpu_studio_settings.json")
        self.settings = self.settings_store.load(str(self.base_dir / "outputs"))
        self.tpu_client = tpu_client or ColabTpuClient()
        self.session_pool = SessionPool()
        self.job_queue = JobQueue(self.base_dir / "tpu_studio_jobs.json")
        self.job_queue.recover_interrupted()

        self.accounts: list[dict[str, Any]] = []
        self._contents: dict[str, Any] = {}
        self._log_offsets: dict[str, int] = {}
        self._unavailable_accounts: dict[str, str] = {}
        self._in_flight_accounts: set[str] = set()
        self.last_error: str = ""
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._poll_interval = poll_interval
        self._dispatcher_thread: Optional[threading.Thread] = None

        if start_dispatcher:
            self._dispatcher_thread = threading.Thread(target=self._run_loop, daemon=True)
            self._dispatcher_thread.start()

    def _setup_logger(self, log_path: Path) -> tuple[logging.Logger, logging.Handler]:
        logger = logging.getLogger("tpu_studio")
        logger.setLevel(logging.DEBUG)
        for h in list(logger.handlers):
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
        handler = RotatingFileHandler(log_path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        return logger, handler

    def read_recent_logs(self, max_lines: int = 250) -> str:
        if not self.log_path.exists():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])

    # ------------------------------------------------------------------
    # Account Management (TPU-only)
    # ------------------------------------------------------------------

    def refresh_accounts(self, reset_unavailable: bool = False) -> list[dict[str, Any]]:
        if reset_unavailable:
            self.reset_unavailable_accounts()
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
                    "unavailable": item["email"] in self._unavailable_accounts,
                    "unavailable_reason": self._unavailable_accounts.get(item["email"], ""),
                }
                for item in listed
            ]
            return list(self.accounts)

    def mark_account_unavailable(self, email: str, reason: str) -> None:
        short = " ".join((reason or "Unavailable").splitlines()).strip()[:200]
        with self._lock:
            self._unavailable_accounts[email] = short
            for a in self.accounts:
                if a["email"] == email:
                    a["unavailable"] = True
                    a["unavailable_reason"] = short
        self.logger.warning("Marked account unavailable for round: %s (%s)", email, short)

    def reset_unavailable_accounts(self) -> None:
        with self._lock:
            self._unavailable_accounts.clear()
            for a in self.accounts:
                a["unavailable"] = False
                a["unavailable_reason"] = ""
        self.logger.info("Reset round-unavailable flags across all accounts")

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

    def _claim_next_candidate(
        self,
        preferred_account: Optional[str] = None,
        tried: Optional[set[str]] = None,
        check_cap: bool = True,
    ) -> Optional[str]:
        tried_set = tried or set()
        with self._lock:
            if not self.accounts:
                self.refresh_accounts()
            active_sessions = [
                s for s in self.session_pool.list_sessions()
                if s.state in ACTIVE_STATES
            ]
            busy_accounts = {s.account for s in active_sessions} | self._in_flight_accounts
            if check_cap and len(busy_accounts) >= self.settings.max_active_sessions:
                raise RuntimeError(
                    f"Max active TPU sessions ({self.settings.max_active_sessions}) reached. Stop one in Account Manager first."
                )
            if preferred_account:
                if preferred_account in tried_set:
                    return None
                if preferred_account in busy_accounts:
                    raise RuntimeError(f"Account {preferred_account} already has an active or provisioning session.")
                self._in_flight_accounts.add(preferred_account)
                return preferred_account
            for acct in self.accounts:
                email = acct["email"]
                if (
                    acct.get("has_token")
                    and acct.get("enabled", True)
                    and email not in busy_accounts
                    and email not in self._unavailable_accounts
                    and email not in tried_set
                ):
                    self._in_flight_accounts.add(email)
                    return email
            return None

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
        first_cand = self._claim_next_candidate(preferred_account=account, check_cap=True)
        if not first_cand:
            raise RuntimeError(
                "No available Colab accounts left in this round (check Account Manager or Reset Unavailable)."
            )
        self.logger.info(
            "Requested TPU session: model=%s tab=%s first_candidate=%s blocking=%s",
            spec.id, tab, first_cand, blocking,
        )

        merged_init = {
            "hbm_mode": self.settings.default_hbm_mode,
            "te_mode": self.settings.default_te_mode,
        }
        if init_params:
            merged_init.update(init_params)

        chosen_holder: list[str] = []

        def _boot_with_failover() -> None:
            last_fail_msg = ""
            tried: set[str] = set()
            cand: Optional[str] = first_cand
            while cand is not None:
                tried.add(cand)
                if self._stop_event.is_set():
                    with self._lock:
                        self._in_flight_accounts.discard(cand)
                    self.logger.info("Aborting TPU failover loop due to shutdown")
                    return

                session_name = f"tpustudio_{len(self.session_pool.list_sessions()) + 1}_{uuid.uuid4().hex[:6]}"
                self.session_pool.start_loading(
                    cand,
                    session_name,
                    spec.id,
                    spec.task_group,
                    state="session_loading",
                    detail=f"Opening TPU v5e-1 session on {cand}...",
                )
                self.logger.info("[PROVISION] Trying TPU v5e-1 on account=%s session=%s model=%s", cand, session_name, spec.id)
                try:
                    ok, msg = self.tpu_client.provision_tpu(cand, session_name)
                except Exception as exc:
                    ok, msg = False, str(exc)

                if not ok:
                    last_fail_msg = msg
                    self.mark_account_unavailable(cand, msg)
                    self.session_pool.remove(cand)
                    try:
                        self.tpu_client.stop_session(cand, session_name)
                    except Exception:
                        pass
                    with self._lock:
                        self._in_flight_accounts.discard(cand)
                    cand = self._claim_next_candidate(preferred_account=account, tried=tried, check_cap=False)
                    continue

                try:
                    contents = self.tpu_client.connect_contents(cand, session_name)
                except Exception as exc:
                    last_fail_msg = str(exc)
                    self.mark_account_unavailable(cand, f"Contents connect failed: {exc}")
                    self.session_pool.remove(cand)
                    try:
                        self.tpu_client.stop_session(cand, session_name)
                    except Exception:
                        pass
                    with self._lock:
                        self._in_flight_accounts.discard(cand)
                    cand = self._claim_next_candidate(preferred_account=account, tried=tried, check_cap=False)
                    continue

                try:
                    self.logger.info("[PROVISION] TPU v5e-1 READY on account=%s session=%s; launching worker...", cand, session_name)
                    with self._lock:
                        self._contents[cand] = contents
                        self._log_offsets[cand] = 0

                    self.session_pool.update_stage(cand, "installing_deps", "Uploading worker & starting setup...")

                    if contents is not None:
                        code_root = Path(__file__).resolve().parent
                        for fname in WORKER_SCRIPTS:
                            src = code_root / fname
                            if src.exists():
                                contents.put_text(f"content/{fname}", src.read_text(encoding="utf-8"))

                    launcher_code = (
                        "import json, os, subprocess, sys\n"
                        "for _d in ('inbox', 'work', 'done', 'status', 'cancel', 'model_cache'):\n"
                        "    os.makedirs('/content/' + _d, exist_ok=True)\n"
                        f"cmd = [sys.executable, '/content/remote_worker.py', "
                        f"'--model-id', {json.dumps(spec.id)}, "
                        f"'--source', {json.dumps(spec.source)}, "
                        f"'--task-group', {json.dumps(spec.task_group)}, "
                        f"'--params-json', {json.dumps(json.dumps(merged_init))}]\n"
                        "log = open('/content/worker.log', 'w', encoding='utf-8')\n"
                        "subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)\n"
                        "print('WORKER_STARTED')\n"
                    )
                    launcher_path = self.base_dir / f"_launch_{cand.replace('@', '_')}_{uuid.uuid4().hex[:6]}.py"
                    launcher_path.write_text(launcher_code, encoding="utf-8")
                    try:
                        rc, out = self.tpu_client.exec_python(cand, session_name, str(launcher_path), timeout=120)
                    finally:
                        launcher_path.unlink(missing_ok=True)

                    if rc != 0:
                        err = f"Failed launching remote worker ({rc}): {out}"
                        self.logger.error("[WORKER LAUNCH] %s on %s", err, cand)
                        self.session_pool.mark_error(cand, err)
                        self.last_error = err
                        return

                    chosen_holder.append(cand)
                    if contents is None:
                        self.session_pool.mark_ready(cand)
                    else:
                        self._poll_session_state(cand)
                        self._pull_remote_worker_log(cand)
                    return
                finally:
                    with self._lock:
                        self._in_flight_accounts.discard(cand)

            summary = f"All accounts failed to provision TPU v5e-1 for {spec.id}: {last_fail_msg}"
            self.last_error = summary
            self.logger.error(summary)
            if blocking:
                raise RuntimeError(summary)

        if blocking:
            _boot_with_failover()
            return chosen_holder[0] if chosen_holder else first_cand
        threading.Thread(target=_boot_with_failover, daemon=True).start()
        return first_cand

    def _pull_remote_worker_log(self, account: str) -> None:
        contents = self._contents.get(account)
        sess = self.session_pool.get(account)
        if contents is None or sess is None:
            return
        try:
            if not contents.exists("content/worker.log"):
                return
            full_text = contents.get_text("content/worker.log")
        except Exception as exc:
            self.logger.debug("Could not read worker.log for %s: %s", account, exc)
            return

        prev_off = self._log_offsets.get(account, 0)
        if len(full_text) < prev_off:
            prev_off = 0
        delta = full_text[prev_off:]
        if not delta:
            return
        self._log_offsets[account] = len(full_text)
        for line in delta.splitlines():
            clean = line.strip()
            if clean:
                self.logger.info("[COLAB %s|%s] %s", account, sess.session_name, clean)

    def _poll_session_state(self, account: str) -> None:
        sess = self.session_pool.get(account)
        if sess is None or sess.state in ("error", "stopped"):
            return
        self._pull_remote_worker_log(account)
        if sess.state == "busy":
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
        state = str(data.get("state") or "")
        detail = str(data.get("detail") or "")
        if state == "ready":
            if sess.state != "ready":
                self.logger.info("[SESSION %s] Transitioned -> ready (%s)", account, detail)
                self.session_pool.mark_ready(account, detail=detail or "Ready to use")
        elif state == "error":
            err = data.get("error") or detail or "Worker initialization error"
            self.logger.error("[SESSION %s] Transitioned -> error (%s)", account, err)
            self.session_pool.mark_error(account, err)
        elif state and (state != sess.state or (detail and detail != sess.detail)):
            self.logger.info("[SESSION %s] Stage %s: %s", account, state, detail)
            self.session_pool.update_stage(account, state, detail=detail)

    def stop_session(self, account: str) -> tuple[bool, str]:
        sess = self.session_pool.get(account)
        ok, msg = (True, "Stopped")
        if sess is not None:
            self.logger.info("Stopping TPU session %s on %s", sess.session_name, account)
            self._pull_remote_worker_log(account)
            try:
                ok, msg = self.tpu_client.stop_session(account, sess.session_name)
            except Exception as exc:
                ok, msg = (False, str(exc))
            self.logger.info("Stop session result for %s (%s): ok=%s msg=%s", account, sess.session_name, ok, msg)
            if sess.job_id:
                self.job_queue.fail_job(sess.job_id, "Session stopped", pool=self.session_pool)
        self.session_pool.remove(account)
        with self._lock:
            self._contents.pop(account, None)
            self._log_offsets.pop(account, None)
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
                if s.state in ACTIVE_STATES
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

    def _upload_and_submit_job(self, contents: Any, job: JobItem) -> None:
        ensure = getattr(contents, "ensure_dir", None)
        if callable(ensure):
            ensure("content/work")
            ensure("content/inbox")

        remote_inputs: list[str] = []
        for idx, local_path in enumerate(job.input_files):
            src = Path(local_path)
            if not src.exists():
                raise FileNotFoundError(f"Missing input file: {local_path}")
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

    def dispatch_once(self) -> bool:
        claimed = self.job_queue.claim_next_job(self.session_pool)
        if claimed is None:
            return False
        job, sess = claimed
        contents = self._contents.get(sess.account)
        if contents is None:
            self.job_queue.fail_job(job.id, "Session connection missing", pool=self.session_pool)
            return False

        try:
            self._upload_and_submit_job(contents, job)
        except FileNotFoundError as exc:
            self.job_queue.fail_job(job.id, str(exc), pool=self.session_pool)
            return False
        except Exception as exc:
            self.logger.warning("Dispatch upload failed for job %s (%s); reconnecting Contents API...", job.id, exc)
            try:
                refreshed = self.tpu_client.connect_contents(sess.account, sess.session_name)
                if refreshed is not None:
                    with self._lock:
                        self._contents[sess.account] = refreshed
                    self._upload_and_submit_job(refreshed, job)
                else:
                    raise exc
            except Exception as exc2:
                err_msg = f"Dispatch failed: {exc2}"
                self.logger.error("Job %s %s", job.id, err_msg)
                self.job_queue.fail_job(job.id, err_msg, pool=self.session_pool)
                return False

        self.logger.info("Dispatched job %s (tab=%s model=%s) -> %s", job.id, job.tab, job.model_id, sess.account)
        return True

    def poll_active_jobs_once(self) -> None:
        for sess in self.session_pool.list_sessions():
            if sess.state in ACTIVE_STATES:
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
                self.logger.info("Completed job %s -> %s", job.id, local_outputs)
            elif stage == "failed":
                err_msg = data.get("error") or "Generation failed"
                self.job_queue.fail_job(job.id, err_msg, pool=self.session_pool)
                self.logger.error("Failed job %s: %s", job.id, err_msg)
            elif stage == "cancelled":
                self.job_queue.cancel_job(job.id, pool=self.session_pool)
                self.logger.info("Cancelled job %s", job.id)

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
            except Exception as exc:
                self.logger.exception("Dispatcher loop error: %s", exc)
            self._stop_event.wait(self._poll_interval)

    def shutdown(self, close_sessions: bool = True) -> None:
        self.logger.info("Shutdown initiated (close_sessions=%s)", close_sessions)
        self._stop_event.set()
        if self._dispatcher_thread is not None and self._dispatcher_thread.is_alive():
            self._dispatcher_thread.join(timeout=2.0)

        if close_sessions:
            sessions = self.session_pool.list_sessions()
            if sessions:
                self.logger.info("Closing %d open TPU session(s)...", len(sessions))
                threads = [
                    threading.Thread(target=self.stop_session, args=(s.account,), daemon=True)
                    for s in sessions
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=20.0)
        self.logger.info("Shutdown complete.")
        try:
            self._log_handler.flush()
            self.logger.removeHandler(self._log_handler)
            self._log_handler.close()
        except Exception:
            pass
