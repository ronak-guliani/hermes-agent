"""Tests for Codex auth — tokens stored in Hermes auth store (~/.hermes/auth.json)."""

import json
import time
import base64
from pathlib import Path

import pytest
import yaml

from hermes_cli.auth import (
    AuthError,
    DEFAULT_CODEX_BASE_URL,
    DEFAULT_GITHUB_COPILOT_BASE_URL,
    PROVIDER_REGISTRY,
    _read_codex_tokens,
    _read_github_copilot_tokens,
    _save_codex_tokens,
    _save_github_copilot_tokens,
    _import_codex_cli_tokens,
    get_codex_auth_status,
    get_github_copilot_auth_status,
    get_provider_auth_state,
    resolve_github_copilot_runtime_credentials,
    resolve_codex_runtime_credentials,
    resolve_provider,
)


def _setup_hermes_auth(
    hermes_home: Path, *, access_token: str = "access", refresh_token: str = "refresh"
):
    """Write Codex tokens into the Hermes auth store."""
    hermes_home.mkdir(parents=True, exist_ok=True)
    auth_store = {
        "version": 1,
        "active_provider": "openai-codex",
        "providers": {
            "openai-codex": {
                "tokens": {
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                },
                "last_refresh": "2026-02-26T00:00:00Z",
                "auth_mode": "chatgpt",
            },
        },
    }
    auth_file = hermes_home / "auth.json"
    auth_file.write_text(json.dumps(auth_store, indent=2))
    return auth_file


def _jwt_with_exp(exp_epoch: int) -> str:
    payload = {"exp": exp_epoch}
    encoded = (
        base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8"))
        .rstrip(b"=")
        .decode("utf-8")
    )
    return f"h.{encoded}.s"


def test_read_codex_tokens_success(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    _setup_hermes_auth(hermes_home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    data = _read_codex_tokens()
    assert data["tokens"]["access_token"] == "access"
    assert data["tokens"]["refresh_token"] == "refresh"


def test_read_codex_tokens_missing(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    # Empty auth store
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    with pytest.raises(AuthError) as exc:
        _read_codex_tokens()
    assert exc.value.code == "codex_auth_missing"


def test_resolve_codex_runtime_credentials_missing_access_token(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    _setup_hermes_auth(hermes_home, access_token="")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    with pytest.raises(AuthError) as exc:
        resolve_codex_runtime_credentials()
    assert exc.value.code == "codex_auth_missing_access_token"
    assert exc.value.relogin_required is True


def test_resolve_codex_runtime_credentials_refreshes_expiring_token(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    expiring_token = _jwt_with_exp(int(time.time()) - 10)
    _setup_hermes_auth(
        hermes_home, access_token=expiring_token, refresh_token="refresh-old"
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    called = {"count": 0}

    def _fake_refresh(tokens, timeout_seconds):
        called["count"] += 1
        return {"access_token": "access-new", "refresh_token": "refresh-new"}

    monkeypatch.setattr("hermes_cli.auth._refresh_codex_auth_tokens", _fake_refresh)

    resolved = resolve_codex_runtime_credentials()

    assert called["count"] == 1
    assert resolved["api_key"] == "access-new"


def test_resolve_codex_runtime_credentials_force_refresh(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    _setup_hermes_auth(
        hermes_home, access_token="access-current", refresh_token="refresh-old"
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    called = {"count": 0}

    def _fake_refresh(tokens, timeout_seconds):
        called["count"] += 1
        return {"access_token": "access-forced", "refresh_token": "refresh-new"}

    monkeypatch.setattr("hermes_cli.auth._refresh_codex_auth_tokens", _fake_refresh)

    resolved = resolve_codex_runtime_credentials(
        force_refresh=True, refresh_if_expiring=False
    )

    assert called["count"] == 1
    assert resolved["api_key"] == "access-forced"


def test_resolve_provider_explicit_codex_does_not_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert resolve_provider("openai-codex") == "openai-codex"


def test_save_codex_tokens_roundtrip(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    _save_codex_tokens({"access_token": "at123", "refresh_token": "rt456"})
    data = _read_codex_tokens()

    assert data["tokens"]["access_token"] == "at123"
    assert data["tokens"]["refresh_token"] == "rt456"


def test_import_codex_cli_tokens(tmp_path, monkeypatch):
    codex_home = tmp_path / "codex-cli"
    codex_home.mkdir(parents=True, exist_ok=True)
    (codex_home / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {"access_token": "cli-at", "refresh_token": "cli-rt"},
            }
        )
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    tokens = _import_codex_cli_tokens()
    assert tokens is not None
    assert tokens["access_token"] == "cli-at"
    assert tokens["refresh_token"] == "cli-rt"


def test_import_codex_cli_tokens_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "nonexistent"))
    assert _import_codex_cli_tokens() is None


def test_codex_tokens_not_written_to_shared_file(tmp_path, monkeypatch):
    """Verify Hermes never writes to ~/.codex/auth.json."""
    hermes_home = tmp_path / "hermes"
    codex_home = tmp_path / "codex-cli"
    hermes_home.mkdir(parents=True, exist_ok=True)
    codex_home.mkdir(parents=True, exist_ok=True)

    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("CODEX_HOME", str(codex_home))

    _save_codex_tokens({"access_token": "hermes-at", "refresh_token": "hermes-rt"})

    # ~/.codex/auth.json should NOT exist
    assert not (codex_home / "auth.json").exists()

    # Hermes auth store should have the tokens
    data = _read_codex_tokens()
    assert data["tokens"]["access_token"] == "hermes-at"


def test_resolve_returns_hermes_auth_store_source(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    _setup_hermes_auth(hermes_home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    creds = resolve_codex_runtime_credentials()
    assert creds["source"] == "hermes-auth-store"
    assert creds["provider"] == "openai-codex"
    assert creds["base_url"] == DEFAULT_CODEX_BASE_URL


def test_read_github_copilot_tokens_success(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "active_provider": "github-copilot",
                "providers": {
                    "github-copilot": {
                        "tokens": {
                            "access_token": "copilot-access",
                            "refresh_token": "copilot-refresh",
                        },
                        "last_refresh": "2026-03-15T00:00:00Z",
                    }
                },
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    data = _read_github_copilot_tokens()

    assert data["tokens"]["access_token"] == "copilot-access"
    assert data["tokens"]["refresh_token"] == "copilot-refresh"


def test_save_github_copilot_tokens_roundtrip_with_enterprise_url(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    _save_github_copilot_tokens(
        {"access_token": "copilot-at", "refresh_token": "copilot-rt"},
        provider_id="github-copilot-enterprise",
        enterprise_url="https://example.ghe.com/",
    )

    data = _read_github_copilot_tokens("github-copilot-enterprise")

    assert data["tokens"]["access_token"] == "copilot-at"
    assert data["provider_id"] == "github-copilot-enterprise"
    assert data["enterprise_url"] == "https://example.ghe.com"


def test_resolve_github_copilot_runtime_credentials_uses_default_headers(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "active_provider": "github-copilot",
                "providers": {
                    "github-copilot": {
                        "tokens": {
                            "access_token": _jwt_with_exp(int(time.time()) + 3600),
                            "refresh_token": "copilot-refresh",
                        },
                        "last_refresh": "2026-03-15T00:00:00Z",
                    }
                },
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    creds = resolve_github_copilot_runtime_credentials()

    assert creds["provider"] == "github-copilot"
    assert creds["base_url"] == DEFAULT_GITHUB_COPILOT_BASE_URL
    assert creds["default_headers"]["Openai-Intent"] == "conversation-edits"
    assert creds["default_headers"]["x-initiator"] == "user"


def test_resolve_github_copilot_runtime_credentials_enterprise_base_url(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "active_provider": "github-copilot-enterprise",
                "providers": {
                    "github-copilot-enterprise": {
                        "tokens": {
                            "access_token": _jwt_with_exp(int(time.time()) + 3600),
                            "refresh_token": "copilot-refresh",
                        },
                        "last_refresh": "2026-03-15T00:00:00Z",
                        "enterprise_url": "example.ghe.com",
                    }
                },
            }
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    creds = resolve_github_copilot_runtime_credentials(
        provider_id="github-copilot-enterprise"
    )

    assert creds["base_url"] == "https://copilot-api.example.ghe.com"
    assert creds["enterprise_url"] == "example.ghe.com"


def test_get_github_copilot_auth_status_reports_error_when_missing(
    tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({"version": 1, "providers": {}}))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    status = get_github_copilot_auth_status("github-copilot")

    assert status["logged_in"] is False
    assert "error" in status


def test_resolve_provider_explicit_copilot_alias_does_not_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    assert resolve_provider("copilot") == "github-copilot"
