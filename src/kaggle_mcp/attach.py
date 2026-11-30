"""`kgsh attach`: run the worker inside an already-open Kaggle notebook via its Jupyter proxy link."""

from __future__ import annotations

import base64
import json
import secrets
import time
import urllib.parse
import uuid
from pathlib import Path

import httpx
import websocket

from .config import ActiveSession, load_active_session, normalize_slot, save_active_session

ATTACHED_KERNEL_REF = "attached/jupyter"
WORKER_PORT = 8765
_WORKER_TEMPLATE = Path(__file__).parent / "remote" / "worker_template.py"
_REMOTE_SCRIPT = "/tmp/kgsh_attached_worker.py"
_REMOTE_LOG = "/tmp/kgsh_attached_worker.log"


def normalize_link(link: str) -> str:
    url = (link or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("Expected the https://... Jupyter proxy link copied from your Kaggle notebook.")
    return url


def build_worker_script(session_id: str, worker_token: str, port: int) -> str:
    cfg = {
        "attached": True,
        "session_id": session_id,
        "worker_token": worker_token,
        "kaggle_username": "",
        "kaggle_secret": "",
        "state_dataset_ref": "",
        "rpc_port": port,
        # Kaggle itself ends the session; the worker must not kill jobs on its own timer.
        "max_lifetime_sec": 10**9,
        "drain_at_sec": 10**9,
    }
    blob = base64.b64encode(json.dumps(cfg).encode()).decode()
    template = _WORKER_TEMPLATE.read_text(encoding="utf-8")
    return template.replace('"__BOOTSTRAP_CONFIG_B64__"', f'"{blob}"', 1)


def _run_in_new_kernel(base: str, code: str, timeout: float = 120.0) -> str:
    """Execute `code` in a temporary Jupyter kernel so the user's notebook state is untouched."""
    with httpx.Client(timeout=30.0) as http:
        resp = http.post(f"{base}/api/kernels", json={"name": "python3"})
        resp.raise_for_status()
        kernel_id = resp.json()["id"]
        try:
            ws = websocket.create_connection(
                f"wss://{base.removeprefix('https://')}/api/kernels/{kernel_id}/channels",
                timeout=timeout,
            )
            msg_id = uuid.uuid4().hex
            header = {"msg_id": msg_id, "msg_type": "execute_request", "username": "kgsh",
                      "session": uuid.uuid4().hex, "version": "5.3"}
            content = {"code": code, "silent": False, "store_history": False,
                       "user_expressions": {}, "allow_stdin": False, "stop_on_error": True}
            ws.send(json.dumps({"header": header, "parent_header": {}, "metadata": {},
                                "channel": "shell", "content": content}))
            output: list[str] = []
            while True:
                msg = json.loads(ws.recv())
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                kind, body = msg["header"]["msg_type"], msg["content"]
                if kind == "stream":
                    output.append(body["text"])
                elif kind == "error":
                    raise RuntimeError(f"Remote start failed: {body['ename']}: {body['evalue']}")
                elif kind == "status" and body["execution_state"] == "idle":
                    break
            ws.close()
            return "".join(output)
        finally:
            http.delete(f"{base}/api/kernels/{kernel_id}")


def _ping(url: str) -> dict | None:
    try:
        resp = httpx.get(f"{url}/ping", timeout=10.0)
        data = resp.json() if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("ok") else None


def attach_session(link: str, slot: str = "1", force: bool = False) -> dict:
    """Start (or reuse) a worker in the linked Kaggle session and register it under `slot`."""
    base = normalize_link(link)
    s = normalize_slot(slot)
    url = f"{base}/proxy/{WORKER_PORT}"

    existing = load_active_session(s)
    if existing and not existing.attached and not force:
        raise RuntimeError(
            f"Slot '{s}' holds a launched Kaggle worker. Run `kgsh down -s {s}` first or pick another slot."
        )

    running = _ping(url)
    if running and not force:
        if existing and existing.tunnel_url == url and existing.session_id == running.get("session_id"):
            return {"slot": s, "attached": True, "reused": True}
        raise RuntimeError(
            "A worker is already running in that session but this slot has no token for it. "
            "Use --force to restart it (this stops its jobs)."
        )

    session_id = secrets.token_hex(12)
    token = secrets.token_hex(32)
    blob = base64.b64encode(build_worker_script(session_id, token, WORKER_PORT).encode()).decode()
    _run_in_new_kernel(
        base,
        f"""
import base64, subprocess, sys, time
subprocess.run(["pkill", "-f", "[k]gsh_attached_worker.py"])
time.sleep(1)
open("{_REMOTE_SCRIPT}", "wb").write(base64.b64decode("{blob}"))
subprocess.Popen([sys.executable, "-u", "{_REMOTE_SCRIPT}"], cwd="/kaggle/working",
    start_new_session=True, stdin=subprocess.DEVNULL,
    stdout=open("{_REMOTE_LOG}", "w"), stderr=subprocess.STDOUT)
""",
    )

    for _ in range(30):
        info = _ping(url)
        if info and info.get("session_id") == session_id:
            break
        time.sleep(1.0)
    else:
        raise RuntimeError(f"Worker did not answer. Check {_REMOTE_LOG} in the notebook.")

    save_active_session(
        ActiveSession(
            session_id=session_id,
            worker_token=token,
            kernel_ref=ATTACHED_KERNEL_REF,
            tunnel_url=url,
            created_at=time.time(),
            status="ready",
            accelerator="attached",
            enable_internet=False,
            attached=True,
        ),
        slot=s,
    )
    return {"slot": s, "attached": True, "reused": False}
