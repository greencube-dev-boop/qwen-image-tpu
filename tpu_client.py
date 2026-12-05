"""TPU-only Google Colab client wrapping `colab` CLI and Contents API."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NEW_CONSOLE = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


def _default_config_root() -> Path:
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "colab-cli-win"


def parse_colab_accounts_output(text: str) -> list[dict[str, Any]]:
    """Parse `colab accounts list` stdout into [{'email': str, 'has_token': bool}, ...]."""
    results: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("accounts:", "active ")):
            continue
        if line.startswith("(no email recorded)"):
            continue
        m = re.match(r"^([^\s]+@[^\s]+)\s+\[([^\]]+)\]", line)
        if not m:
            continue
        email = m.group(1).strip()
        flags = m.group(2).lower()
        has_token = "token" in flags and "no token" not in flags
        results.append({"email": email, "has_token": has_token})
    return results


def load_session_connection(
    account: str,
    session_name: str,
    config_root: str | Path | None = None,
) -> tuple[str, str]:
    """Read (url, token) for an active Colab session from colab-cli-win's store."""
    root = Path(config_root) if config_root is not None else _default_config_root()
    candidates = [
        root / "accounts" / account / "sessions.json",
        root / "sessions.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        sessions = data.get("sessions", data)
        if isinstance(sessions, dict):
            entry = sessions.get(session_name)
            if isinstance(entry, dict) and entry.get("url") and entry.get("token"):
                return str(entry["url"]), str(entry["token"])
        elif isinstance(sessions, list):
            for entry in sessions:
                if isinstance(entry, dict) and entry.get("name") == session_name and entry.get("url"):
                    return str(entry["url"]), str(entry.get("token", ""))
    raise FileNotFoundError(f"Session '{session_name}' connection info not found for {account}")


_LOGGER = logging.getLogger("tpu_studio")


def _default_cmd_runner(cmd: list[str], timeout: int = 180) -> tuple[int, str]:
    t0 = time.time()
    _LOGGER.debug("CLI exec: %s (timeout=%ss)", " ".join(cmd), timeout)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        _LOGGER.debug("CLI done (%d in %.2fs): %s", proc.returncode, time.time() - t0, out[:600])
        return proc.returncode, out
    except subprocess.TimeoutExpired as exc:
        partial = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        msg = f"Command timed out after {timeout}s: {' '.join(cmd)} {partial}".strip()
        _LOGGER.warning("CLI timeout: %s", msg)
        return -1, msg
    except Exception as exc:
        _LOGGER.exception("CLI failed: %s", exc)
        return -1, str(exc)


class ColabContentsClient:
    """Direct HTTPS client for Colab Runtime Proxy `/api/contents/...`."""

    def __init__(
        self,
        base_url: str,
        token: str,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self._opener = opener or urllib.request.urlopen

    def _request(
        self,
        method: str,
        remote_path: str,
        payload: dict[str, Any] | None = None,
        query: str = "",
        timeout: int = 45,
    ) -> dict[str, Any]:
        rel = remote_path.lstrip("/")
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in rel.split("/"))
        url = f"{self.base_url}/api/contents/{encoded_path}"
        if query:
            url = f"{url}?{query}"
        headers = {"X-Colab-Runtime-Proxy-Token": self.token}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        with self._opener(req, timeout=timeout) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8")) if raw else {}

    def put_text(self, remote_path: str, text: str) -> None:
        self._request(
            "PUT",
            remote_path,
            payload={"type": "file", "format": "text", "content": text},
        )

    def put_bytes(self, remote_path: str, raw: bytes) -> None:
        b64 = base64.b64encode(raw).decode("ascii")
        self._request(
            "PUT",
            remote_path,
            payload={"type": "file", "format": "base64", "content": b64},
        )

    def get_text(self, remote_path: str) -> str:
        data = self._request("GET", remote_path, query="content=1&format=text")
        return str(data.get("content", ""))

    def get_bytes(self, remote_path: str) -> bytes:
        data = self._request("GET", remote_path, query="content=1&format=base64")
        content = data.get("content", "")
        if data.get("format") == "base64":
            return base64.b64decode(content)
        return str(content).encode("utf-8")

    def list_dir(self, remote_path: str = "content") -> list[dict[str, Any]]:
        data = self._request("GET", remote_path, query="content=1")
        items = data.get("content")
        return items if isinstance(items, list) else []

    def exists(self, remote_path: str) -> bool:
        try:
            self._request("GET", remote_path, query="content=0")
            return True
        except Exception:
            return False

    def ensure_dir(self, remote_dir: str) -> None:
        if self.exists(remote_dir):
            return
        try:
            self._request("PUT", remote_dir, payload={"type": "directory"})
        except Exception as exc:
            _LOGGER.debug("ensure_dir(%s) ignored: %s", remote_dir, exc)

    def delete(self, remote_path: str) -> None:
        try:
            self._request("DELETE", remote_path)
        except Exception:
            pass


class ColabTpuClient:
    """Manages Colab accounts and TPU-only (`v5e1`) sessions via `colab` CLI."""

    def __init__(
        self,
        cmd_runner: Callable[[list[str], int], tuple[int, str]] | None = None,
        config_root: str | Path | None = None,
    ) -> None:
        self._run = cmd_runner or _default_cmd_runner
        self._config_root = Path(config_root) if config_root is not None else None

    def list_accounts(self) -> list[dict[str, Any]]:
        rc, out = self._run(["colab", "accounts", "list"], 30)
        if rc != 0:
            return []
        return parse_colab_accounts_output(out)

    def add_account(self, email: str) -> None:
        subprocess.Popen(["colab", "accounts", "add", email.strip()], creationflags=_NEW_CONSOLE)

    def remove_account(self, account: str) -> tuple[bool, str]:
        rc, out = self._run(["colab", "accounts", "delete", account], 30)
        return rc == 0, out

    def check_usage(self, account: str) -> tuple[bool, str]:
        rc, out = self._run(["colab", "-a", account, "usage"], 30)
        return rc == 0, out

    def provision_tpu(self, account: str, session_name: str, timeout: int = 120) -> tuple[bool, str]:
        """Provision a TPU v5e1 runtime for `account`. Never uses GPU or CPU."""
        cmd = ["colab", "-a", account, "new", "-s", session_name, "--tpu", "v5e1"]
        rc, out = self._run(cmd, timeout)
        if rc == 0 and "READY" in out:
            return True, out
        return False, out or f"colab exited with {rc}"

    def stop_session(self, account: str, session_name: str) -> tuple[bool, str]:
        rc, out = self._run(["colab", "-a", account, "stop", "-s", session_name], 60)
        if "not found" in out.lower() and self._run is _default_cmd_runner:
            self._unassign_server_side(account)
        return rc == 0, out

    def _unassign_server_side(self, account: str) -> None:
        """Best-effort cleanup if `colab new` timed out before saving sessions.json."""
        try:
            cmd = [
                "python",
                "-c",
                "import os; os.environ['COLAB_CLI_ACCOUNT']="
                + repr(account)
                + "; from colab_cli.common import State; s=State(); "
                + "[s.client.unassign(a.endpoint) for a in s.client.list_assignments()]",
            ]
            self._run(cmd, 30)
        except Exception as exc:
            _LOGGER.debug("Server-side unassign skipped for %s: %s", account, exc)

    def exec_python(self, account: str, session_name: str, script_path: str, timeout: int = 180) -> tuple[int, str]:
        cmd = ["colab", "-a", account, "exec", "-s", session_name, "-f", script_path, "--timeout", str(timeout)]
        return self._run(cmd, timeout + 30)

    def connect_contents(self, account: str, session_name: str) -> ColabContentsClient:
        url, token = load_session_connection(account, session_name, config_root=self._config_root)
        return ColabContentsClient(url, token)
