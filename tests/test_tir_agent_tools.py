# Basic-Lite TRACE
# Copyright © 2026 Miguel19x
# Todos los derechos reservados.
# SPDX-License-Identifier: LicenseRef-Basic-Lite-TRACE-Source-Available
# Véanse LICENSE.txt y THIRD_PARTY_NOTICES.md.

"""Tests unitarios de herramientas portables de agente TIR y cliente web anti-SSRF."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from trace.tir.sandbox import Sandbox, SandboxPolicy, SandboxViolationError
from trace.tir.tools import TIRToolRegistry
from trace.tir.web import WebToolClient, strip_html_to_text, validate_public_url


def _fake_resolve_factory(ip: str):
    def _resolve(host: str, port: int | None = None):
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 80))]

    return _resolve


# --- Sandbox.edit_file ---


def test_edit_file_replaces_unique_substring(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=True))
    sb.write_file("app.py", "x = 1\ny = 2\n")

    res = sb.edit_file("app.py", "y = 2", "y = 42")

    assert res["path"] == "app.py"
    assert res["replaced"] == 1
    assert res["bytes_written"] == len(b"x = 1\ny = 42\n")
    assert sb.read_file("app.py") == "x = 1\ny = 42\n"


def test_edit_file_raises_when_file_missing(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=True))
    with pytest.raises(FileNotFoundError):
        sb.edit_file("missing.py", "a", "b")


def test_edit_file_raises_when_target_not_found(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=True))
    sb.write_file("app.py", "hello world\n")
    with pytest.raises(ValueError):
        sb.edit_file("app.py", "nonexistent", "replacement")


def test_edit_file_raises_on_ambiguous_multi_match(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=True))
    sb.write_file("app.py", "dup\ndup\n")
    with pytest.raises(ValueError):
        sb.edit_file("app.py", "dup", "unique")
    assert sb.read_file("app.py") == "dup\ndup\n"


def test_edit_file_raises_on_empty_old_str(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=True))
    sb.write_file("app.py", "hello\n")
    with pytest.raises(ValueError):
        sb.edit_file("app.py", "", "world")


def test_edit_file_blocks_read_only_sandbox(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path, allow_write=False))
    with pytest.raises(SandboxViolationError):
        sb.edit_file("app.py", "x = 1", "x = 2")
    assert sb.blocked_count == 1


# --- Sandbox.grep_search ---


def test_grep_search_finds_matches_in_single_file(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    sb.write_file("notes.txt", "alpha\nbeta needle\ngamma\nneedle again\n")

    hits = sb.grep_search("needle", "notes.txt")

    assert hits == [
        {"path": "notes.txt", "line": 2, "text": "beta needle"},
        {"path": "notes.txt", "line": 4, "text": "needle again"},
    ]


def test_grep_search_skips_forbidden_directories(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    sb.write_file("src/ok.py", "token = 'SECRET_MATCH'\n")
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "leak.txt").write_text("SECRET_MATCH\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("SECRET_MATCH\n", encoding="utf-8")

    hits = sb.grep_search("SECRET_MATCH", ".")

    assert hits == [{"path": "src/ok.py", "line": 1, "text": "token = 'SECRET_MATCH'"}]


def test_grep_search_respects_max_matches_cap(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    sb.write_file("many.txt", "\n".join(f"hit {i}" for i in range(20)))

    hits = sb.grep_search("hit", "many.txt", max_matches=3)

    assert len(hits) == 3
    assert [h["line"] for h in hits] == [1, 2, 3]


# --- Sandbox.probe_environment ---


def test_probe_environment_reports_os_bins_summary(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    env_info = sb.probe_environment()

    assert env_info["os"] in {"linux", "windows", "macos"}
    assert isinstance(env_info["available_bins"], list)
    assert env_info["available_bins"] == sorted(env_info["available_bins"])
    assert set(env_info["available_bins"]).issubset(sb.policy.allowed_commands)
    assert env_info["summary"].startswith(f"Env: os={env_info['os']} | bins=[")


def test_run_command_resolves_python3_to_sys_executable_on_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    sb.write_file("hello.py", "print('ok')\n")

    captured: dict[str, object] = {}

    class _FakeProc:
        returncode = 0
        stdout = "ok\n"
        stderr = ""

    def _fake_run(argv, **kwargs):
        captured["argv"] = argv
        return _FakeProc()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("trace.tir.sandbox.subprocess.run", _fake_run)

    res = sb.run_command(["python3", "hello.py"])
    assert res["returncode"] == 0
    assert captured["argv"][0] == sys.executable


# --- Web Anti-SSRF & HTML Stripping ---


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1/admin",
        "http://localhost:8080/secret",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "http://service.internal/api",
        "http://printer.local/",
        "ftp://example.com/file",
    ],
)
def test_validate_public_url_blocks_ssrf_targets(bad_url: str):
    with pytest.raises(SandboxViolationError):
        validate_public_url(bad_url, resolve_fn=_fake_resolve_factory("93.184.216.34"))


def test_validate_public_url_blocks_dns_resolving_to_private_ip():
    with pytest.raises(SandboxViolationError):
        validate_public_url("https://rebind.example.com/data", resolve_fn=_fake_resolve_factory("10.0.0.1"))


def test_validate_public_url_allows_public_https_url():
    result = validate_public_url("https://example.com/docs", resolve_fn=_fake_resolve_factory("93.184.216.34"))
    assert result == "https://example.com/docs"


def test_strip_html_to_text_removes_script_style_tags():
    raw = (
        "<html><head><style>body{color:red;}</style>"
        "<script>alert('xss')</script></head>"
        "<body><h1>Title</h1><p>Hello   world.</p></body></html>"
    )
    clean = strip_html_to_text(raw, max_chars=200)
    assert "alert" not in clean
    assert "color:red" not in clean
    assert clean == "Title Hello world."


def test_strip_html_to_text_truncates_to_max_chars():
    raw = "<p>" + ("abcdefghij" * 20) + "</p>"
    clean = strip_html_to_text(raw, max_chars=25)
    assert len(clean) == 25


# --- TIRToolRegistry Wiring ---


def test_tir_registry_hides_web_tools_when_allow_web_false(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    client = WebToolClient(
        search_fn=lambda q, k: [{"title": "T", "url": "https://example.com", "snippet": "S"}],
        fetch_fn=lambda u: "<p>body</p>",
        resolve_fn=_fake_resolve_factory("93.184.216.34"),
    )
    reg = TIRToolRegistry(sandbox=sb, web_client=client, allow_web=False)

    assert "web_search" not in reg.available_tools()
    assert "web_fetch" not in reg.available_tools()
    assert reg.dispatch("web_search", {"query": "test"})["ok"] is False
    assert reg.dispatch("web_fetch", {"url": "https://example.com"})["ok"] is False


def test_tir_registry_dispatches_web_tools_when_allow_web_true(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    client = WebToolClient(
        search_fn=lambda q, k: [{"title": f"Hit {q}", "url": "https://example.com", "snippet": "Summary"}],
        fetch_fn=lambda u: "<html><body><p>Clean content</p></body></html>",
        resolve_fn=_fake_resolve_factory("93.184.216.34"),
    )
    reg = TIRToolRegistry(sandbox=sb, web_client=client, allow_web=True)

    assert "web_search" in reg.available_tools()
    assert "web_fetch" in reg.available_tools()

    search_res = reg.dispatch("web_search", {"query": "trace", "top_k": 1})
    assert search_res == {
        "ok": True,
        "results": [{"title": "Hit trace", "url": "https://example.com", "snippet": "Summary"}],
    }

    fetch_res = reg.dispatch("web_fetch", {"url": "https://example.com/page"})
    assert fetch_res == {"ok": True, "url": "https://example.com/page", "text": "Clean content"}


def test_tir_registry_dispatches_edit_file_grep_search(tmp_path: Path):
    sb = Sandbox(SandboxPolicy(root_dir=tmp_path))
    sb.write_file("code.py", "val = 10\n")
    reg = TIRToolRegistry(sandbox=sb)

    assert "edit_file" in reg.available_tools()
    assert "grep_search" in reg.available_tools()

    edit_res = reg.dispatch("edit_file", {"path": "code.py", "old_str": "10", "new_str": "99"})
    assert edit_res["ok"] is True
    assert edit_res["replaced"] == 1

    grep_res = reg.dispatch("grep_search", {"pattern": "99", "path": "."})
    assert grep_res == {
        "ok": True,
        "matches": [{"path": "code.py", "line": 1, "text": "val = 99"}],
    }


def test_dispatch_calc_returns_error_dict_on_syntax_error() -> None:
    reg = TIRToolRegistry()
    res = reg.dispatch("calc", {"expr": "(18 * 27) + (34 * 15) + (12 * 41"})
    assert res["ok"] is False
    assert res["blocked"] is False
    assert "error" in res and res["error"]
