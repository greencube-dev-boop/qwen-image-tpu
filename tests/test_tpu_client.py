import json
from pathlib import Path
import types


def test_list_accounts_parses_colab_cli_output():
    from tpu_client import parse_colab_accounts_output

    sample = (
        "accounts:\n"
        "  20bhanu00@gmail.com  [token]  last used: 2026-12-03\n"
        "  (no email recorded)  [current, token]  last used: never\n"
        "  kkd.kavindu@gmail.com  [token]  last used: 2026-12-04\n"
        "  dead@gmail.com  [no token]  last used: never\n"
    )
    accts = parse_colab_accounts_output(sample)
    assert accts == [
        {"email": "20bhanu00@gmail.com", "has_token": True},
        {"email": "kkd.kavindu@gmail.com", "has_token": True},
        {"email": "dead@gmail.com", "has_token": False},
    ]


def test_provision_tpu_enforces_tpu_v5e1_and_handles_quota():
    from tpu_client import ColabTpuClient

    cmds = []

    def fake_run(cmd, timeout=180):
        cmds.append(cmd)
        if "ok@gmail.com" in cmd:
            return 0, "[colab] Creating session 't1'...\n[colab] Session READY.\n"
        return 1, "Allocation refused (precondition failed)"

    client = ColabTpuClient(cmd_runner=fake_run)
    ok, msg = client.provision_tpu("ok@gmail.com", "t1")
    assert ok is True
    assert "READY" in msg
    assert "--tpu" in cmds[0] and "v5e1" in cmds[0]
    assert "--gpu" not in cmds[0]

    ok2, msg2 = client.provision_tpu("quota@gmail.com", "t2")
    assert ok2 is False
    assert "Allocation refused" in msg2


def test_load_session_connection_reads_account_store(tmp_path):
    from tpu_client import load_session_connection

    acct_dir = tmp_path / "accounts" / "u1@gmail.com"
    acct_dir.mkdir(parents=True)
    (acct_dir / "sessions.json").write_text(
        json.dumps({"sessions": {"s1": {"url": "https://proxy.example", "token": "tok123"}}}),
        encoding="utf-8",
    )
    url, token = load_session_connection("u1@gmail.com", "s1", config_root=tmp_path)
    assert url == "https://proxy.example"
    assert token == "tok123"


def test_contents_client_uploads_and_downloads_via_proxy_headers():
    from tpu_client import ColabContentsClient

    calls = []

    class FakeResp:
        def __init__(self, status, body):
            self.status = status
            self._body = body

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_opener(req, timeout=30):
        calls.append((req.get_method(), req.full_url, dict(req.header_items()), req.data))
        if req.get_method() == "GET" and "format=base64" in req.full_url:
            import base64

            raw = base64.b64encode(b"PNGDATA").decode("ascii")
            return FakeResp(200, json.dumps({"content": raw, "format": "base64"}).encode())
        return FakeResp(200, json.dumps({"ok": True}).encode())

    c = ColabContentsClient("https://proxy.example", "tok123", opener=fake_opener)
    c.put_text("content/inbox/j1.json", '{"id":"j1"}')
    assert calls[0][0] == "PUT"
    assert calls[0][2]["X-colab-runtime-proxy-token"] == "tok123"

    data = c.get_bytes("content/done/out.png")
    assert data == b"PNGDATA"
