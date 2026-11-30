"""`kgsh attach`: sessions we did not launch must never be touched through the Kaggle API."""

from __future__ import annotations

import ast
import base64
import json
from typing import Any

import pytest

from kaggle_mcp import attach, client, launcher
from kaggle_mcp.client import WorkerClient
from kaggle_mcp.config import ActiveSession, Settings, load_active_session, save_active_session

LINK = "https://kkb-production.jupyter-proxy.kaggle.net/k/1/tok/proxy"


def _attached() -> ActiveSession:
    sess = ActiveSession(
        session_id="s1",
        worker_token="t",
        kernel_ref=attach.ATTACHED_KERNEL_REF,
        tunnel_url=f"{LINK}/proxy/8765",
        attached=True,
    )
    save_active_session(sess, slot="1")
    return sess


def _forbid_kaggle_api(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Kaggle API used for an attached session")

    monkeypatch.setattr(launcher, "get_kaggle_api", _boom)
    monkeypatch.setattr(client, "get_kaggle_api", _boom)


def test_down_never_uses_kaggle_api(
    isolated_state_dir, sample_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_kaggle_api(monkeypatch)
    _attached()

    def _fail(_self: WorkerClient) -> dict:
        raise RuntimeError("HTTP 530")

    monkeypatch.setattr(WorkerClient, "shutdown", _fail)
    kept = launcher.shutdown_slot(sample_settings, "1")
    assert kept["stopped"] is False and load_active_session("1") is not None

    forced = launcher.shutdown_slot(sample_settings, "1", force=True)
    assert forced["detached"] is True and load_active_session("1") is None

    _attached()
    monkeypatch.setattr(WorkerClient, "shutdown", lambda _self: {"ok": True})
    assert launcher.shutdown_slot(sample_settings, "1")["stopped"] is True
    assert load_active_session("1") is None


def test_up_and_refresh_leave_attached_session_alone(
    isolated_state_dir, sample_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_kaggle_api(monkeypatch)
    sess = _attached()
    assert WorkerClient(sample_settings)._refresh_endpoint(sess) is None
    with pytest.raises(RuntimeError, match="attached"):
        launcher.launch_worker(sample_settings, slot="1", force_new=True)
    assert load_active_session("1") == sess


def test_worker_script_is_offline_and_carries_no_credentials() -> None:
    script = attach.build_worker_script("sid", "tok", 8765)
    ast.parse(script)
    blob = script.split('BOOTSTRAP_CONFIG_B64 = "', 1)[1].split('"', 1)[0]
    cfg = json.loads(base64.b64decode(blob))
    assert cfg["attached"] is True
    assert cfg["kaggle_username"] == cfg["kaggle_secret"] == ""
    assert "ts_authkey" not in cfg
    assert "if ATTACHED:" in script


@pytest.mark.parametrize("bad", ["", "http://x.kaggle.net/proxy", "kaggle.net/k/1/proxy"])
def test_link_must_be_https(bad: str) -> None:
    with pytest.raises(ValueError):
        attach.normalize_link(bad)
