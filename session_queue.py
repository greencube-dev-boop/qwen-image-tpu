"""
Thread-safe session pool and job queue with JSON atomic persistence.
"""
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class SessionInfo:
    """Represents a TPU session for an account."""
    account: str
    session_name: str
    model_id: str
    task_group: str
    state: str = "session_loading"  # session_loading, installing_deps, downloading_model, converting_model, loading_model, testing_model, ready, busy, error, stopped
    detail: str = ""
    current_job_label: str = ""
    session_url: str = ""
    token: str = ""
    error: str = ""
    job_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionInfo":
        return cls(**data)


@dataclass
class JobItem:
    """Represents a job in the queue."""
    id: str
    tab: str
    model_id: str
    params: dict[str, Any]
    input_files: list[str] = field(default_factory=list)
    status: str = "queued"  # queued, running, completed, failed, cancelled
    progress: Optional[float] = None
    detail: str = ""
    output_paths: list[str] = field(default_factory=list)
    error: str = ""
    assigned_account: Optional[str] = None
    preferred_account: Optional[str] = None
    preview_path: str = ""
    pool: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    completed_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobItem":
        return cls(**data)


_TAB_TO_POOL = {
    "image_create": "qwen_image",
    "image_edit": "qwen_image",
    "svg_maker": "svg",
    "enhancer": "enhancer",
}


def _tab_to_pool(tab: str) -> str:
    return _TAB_TO_POOL.get(tab, "custom")


class SessionPool:
    """Thread-safe pool tracking TPU sessions per account."""

    def __init__(self):
        self._sessions: dict[str, SessionInfo] = {}
        self._lock = threading.RLock()

    def _persist(self) -> None:
        # Sessions are not persisted - only job queue persists
        pass

    def start_loading(
        self,
        account: str,
        session_name: str,
        model_id: str,
        task_group: str,
        session_url: str = "",
        token: str = "",
        state: str = "session_loading",
        detail: str = "Opening Colab TPU v5e-1 session...",
    ) -> SessionInfo:
        with self._lock:
            if account in self._sessions:
                # Update existing session
                sess = self._sessions[account]
                sess.session_name = session_name
                sess.model_id = model_id
                sess.task_group = task_group
                sess.session_url = session_url
                sess.token = token
                sess.state = state
                sess.detail = detail
                sess.current_job_label = ""
                sess.error = ""
                sess.job_id = None
                sess.updated_at = time.time()
            else:
                sess = SessionInfo(
                    account=account,
                    session_name=session_name,
                    model_id=model_id,
                    task_group=task_group,
                    state=state,
                    detail=detail,
                    session_url=session_url,
                    token=token,
                )
                self._sessions[account] = sess
            return sess

    def update_stage(
        self,
        account: str,
        state: str,
        detail: str = "",
    ) -> Optional[SessionInfo]:
        with self._lock:
            sess = self._sessions.get(account)
            if sess:
                sess.state = state
                if detail:
                    sess.detail = detail
                if state == "ready":
                    sess.job_id = None
                    sess.current_job_label = ""
                    sess.error = ""
                sess.updated_at = time.time()
            return sess

    def mark_ready(self, account: str, detail: str = "Ready to use") -> Optional[SessionInfo]:
        with self._lock:
            sess = self._sessions.get(account)
            if sess:
                sess.state = "ready"
                sess.detail = detail
                sess.error = ""
                sess.job_id = None
                sess.current_job_label = ""
                sess.updated_at = time.time()
            return sess

    def mark_busy(self, account: str, job_id: str, job_label: str = "") -> Optional[SessionInfo]:
        with self._lock:
            sess = self._sessions.get(account)
            if sess:
                sess.state = "busy"
                sess.job_id = job_id
                sess.current_job_label = job_label or job_id[:8]
                sess.detail = f"Running {sess.current_job_label}"
                sess.updated_at = time.time()
            return sess

    def mark_error(self, account: str, error: str) -> Optional[SessionInfo]:
        with self._lock:
            sess = self._sessions.get(account)
            if sess:
                sess.state = "error"
                sess.error = error
                sess.detail = error
                sess.job_id = None
                sess.current_job_label = ""
                sess.updated_at = time.time()
            return sess

    def remove(self, account: str) -> bool:
        with self._lock:
            if account in self._sessions:
                del self._sessions[account]
                return True
            return False

    def get(self, account: str) -> Optional[SessionInfo]:
        with self._lock:
            return self._sessions.get(account)

    def list_sessions(
        self,
        task_group: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> list[SessionInfo]:
        with self._lock:
            result = list(self._sessions.values())
            if task_group:
                result = [s for s in result if s.task_group == task_group]
            if model_id:
                result = [s for s in result if s.model_id == model_id]
            return result

    def find_ready_session(
        self,
        model_id: str,
        preferred_account: Optional[str] = None,
    ) -> Optional[SessionInfo]:
        with self._lock:
            if preferred_account:
                sess = self._sessions.get(preferred_account)
                if sess and sess.state == "ready" and sess.model_id == model_id:
                    return sess
                return None

            # Find any ready session matching the model_id
            for sess in self._sessions.values():
                if sess.state == "ready" and sess.model_id == model_id:
                    return sess
            return None


class JobQueue:
    """Thread-safe job queue with JSON atomic persistence."""

    def __init__(self, state_path: str | os.PathLike):
        self._state_path = str(state_path)
        self._jobs: dict[str, JobItem] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self) -> None:
        with self._lock:
            if os.path.exists(self._state_path):
                try:
                    with open(self._state_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    for job_data in data.get("jobs", []):
                        job = JobItem.from_dict(job_data)
                        job.pool = _tab_to_pool(job.tab)
                        self._jobs[job.id] = job
                except (json.JSONDecodeError, KeyError):
                    # Corrupted file, start fresh
                    self._jobs = {}

    def _save(self) -> None:
        with self._lock:
            data = {"jobs": [job.to_dict() for job in self._jobs.values()]}
            # Atomic write using os.replace
            tmp_path = self._state_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self._state_path)

    def enqueue(
        self,
        tab: str,
        model_id: str,
        params: dict[str, Any],
        input_files: Optional[list[str]] = None,
        preferred_account: Optional[str] = None,
    ) -> JobItem:
        with self._lock:
            pool = _tab_to_pool(tab)
            job = JobItem(
                id=str(uuid.uuid4()),
                tab=tab,
                model_id=model_id,
                params=params,
                input_files=input_files or [],
                preferred_account=preferred_account,
                pool=pool,
            )
            self._jobs[job.id] = job
            self._save()
            return job

    def list_jobs(
        self,
        pool: Optional[str] = None,
        tab: Optional[str] = None,
    ) -> list[JobItem]:
        with self._lock:
            result = list(self._jobs.values())
            if pool:
                result = [j for j in result if j.pool == pool]
            if tab:
                result = [j for j in result if j.tab == tab]
            # Sort by created_at (oldest first)
            result.sort(key=lambda j: j.created_at)
            return result

    def get(self, job_id: str) -> Optional[JobItem]:
        with self._lock:
            return self._jobs.get(job_id)

    def claim_next_job(self, session_pool: SessionPool) -> Optional[tuple[JobItem, SessionInfo]]:
        with self._lock:
            # Find queued jobs that can be assigned to a ready session
            for job in self._jobs.values():
                if job.status != "queued":
                    continue

                # Find a ready session for this job's model
                session = session_pool.find_ready_session(job.model_id, preferred_account=job.preferred_account)
                if session:
                    # Assign job to session
                    job.status = "running"
                    job.assigned_account = session.account
                    job.started_at = time.time()
                    job.updated_at = time.time()

                    prompt = str((job.params or {}).get("prompt") or "").strip()
                    if prompt:
                        label = f"{job.tab} [{job.id[:6]}]: {prompt[:38]}"
                    elif job.input_files:
                        label = f"{job.tab} [{job.id[:6]}]: {os.path.basename(job.input_files[0])}"
                    else:
                        label = f"{job.tab} [{job.id[:6]}] ({job.model_id})"

                    session_pool.mark_busy(session.account, job.id, job_label=label)

                    self._save()
                    return (job, session)

            return None

    def update_progress(
        self,
        job_id: str,
        status: str,
        progress: Optional[float] = None,
        detail: str = "",
    ) -> Optional[JobItem]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = status
                if progress is not None:
                    job.progress = progress
                job.detail = detail
                job.updated_at = time.time()
                self._save()
            return job

    def complete_job(
        self,
        job_id: str,
        output_paths: list[str],
        pool: Optional[SessionPool] = None,
        preview_path: str = "",
    ) -> Optional[JobItem]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = "completed"
                job.output_paths = output_paths
                job.preview_path = preview_path or (output_paths[0] if output_paths else "")
                job.completed_at = time.time()
                job.updated_at = time.time()
                job.progress = 1.0

                if pool and job.assigned_account:
                    pool.mark_ready(job.assigned_account)

                self._save()
            return job

    def fail_job(
        self,
        job_id: str,
        error: str,
        pool: Optional[SessionPool] = None,
    ) -> Optional[JobItem]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = "failed"
                job.error = error
                job.completed_at = time.time()
                job.updated_at = time.time()

                if pool and job.assigned_account:
                    pool.mark_error(job.assigned_account, error)

                self._save()
            return job

    def cancel_job(
        self,
        job_id: str,
        pool: Optional[SessionPool] = None,
    ) -> Optional[JobItem]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                was_running = job.status == "running"
                job.status = "cancelled"
                job.completed_at = time.time()
                job.updated_at = time.time()

                if pool and job.assigned_account and was_running:
                    pool.mark_ready(job.assigned_account)

                self._save()
            return job

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                self._save()
                return True
            return False

    def move_up(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status != "queued":
                return False

            # Find the previous queued job in the same pool
            queued_jobs = [j for j in self._jobs.values() if j.status == "queued" and j.pool == job.pool]
            queued_jobs.sort(key=lambda j: j.created_at)

            idx = next((i for i, j in enumerate(queued_jobs) if j.id == job_id), -1)
            if idx <= 0:
                return False

            # Swap created_at to change order
            prev_job = queued_jobs[idx - 1]
            job.created_at, prev_job.created_at = prev_job.created_at, job.created_at
            job.updated_at = time.time()
            prev_job.updated_at = time.time()
            self._save()
            return True

    def move_down(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.status != "queued":
                return False

            # Find the next queued job in the same pool
            queued_jobs = [j for j in self._jobs.values() if j.status == "queued" and j.pool == job.pool]
            queued_jobs.sort(key=lambda j: j.created_at)

            idx = next((i for i, j in enumerate(queued_jobs) if j.id == job_id), -1)
            if idx < 0 or idx >= len(queued_jobs) - 1:
                return False

            # Swap created_at to change order
            next_job = queued_jobs[idx + 1]
            job.created_at, next_job.created_at = next_job.created_at, job.created_at
            job.updated_at = time.time()
            next_job.updated_at = time.time()
            self._save()
            return True

    def clear_completed(self) -> int:
        with self._lock:
            to_delete = [
                job_id for job_id, job in self._jobs.items()
                if job.status in ("completed", "failed", "cancelled")
            ]
            for job_id in to_delete:
                del self._jobs[job_id]
            if to_delete:
                self._save()
            return len(to_delete)

    def recover_interrupted(self) -> int:
        with self._lock:
            recovered = 0
            for job in self._jobs.values():
                if job.status == "running":
                    job.status = "queued"
                    job.assigned_account = None
                    job.started_at = None
                    job.progress = None
                    job.detail = ""
                    job.updated_at = time.time()
                    recovered += 1
            if recovered:
                self._save()
            return recovered