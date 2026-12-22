"""Tests for Section 10 Sovereignty, Secret Scanning, and Provenance Auditor.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

import os

import pytest

from autonomous_swarm_cbf.audit import SovereigntyAndSecretAuditor


def test_auditor_clean_codebase():
    auditor = SovereigntyAndSecretAuditor()
    # Audit own source directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg_dir = os.path.join(base_dir, "autonomous_swarm_cbf")

    res = auditor.audit_file_or_directory(pkg_dir)
    assert res["release_veto"] is False
    assert len(res["secret_findings"]) == 0
    assert len(res["provenance_violations"]) == 0
    assert res["files_scanned"] >= 5


def test_auditor_detects_secret():
    auditor = SovereigntyAndSecretAuditor()
    synthetic_code = """
    # Dummy module
    api_key = "sk-12345678901234567890123456789012"
    """
    findings = auditor.audit_secrets(synthetic_code)
    assert len(findings) > 0
    assert findings[0]["severity"] == "CRITICAL"


def test_auditor_provenance_verification():
    auditor = SovereigntyAndSecretAuditor()
    compliant_code = """
    # Author: Lakshitha Dananjaya (devsoniclk)
    # Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
    """
    res_comp = auditor.audit_provenance(compliant_code)
    assert res_comp["is_compliant"] is True

    non_compliant_code = """
    # Unknown Author
    print("hello world")
    """
    res_non_comp = auditor.audit_provenance(non_compliant_code)
    assert res_non_comp["is_compliant"] is False
    assert res_non_comp["verdict"] == "VETO_MISSING_PROVENANCE"


def test_auditor_license():
    auditor = SovereigntyAndSecretAuditor()
    mit_license = "MIT License Copyright 2026 Lakshitha Dananjaya"
    gpl_license = "GNU GENERAL PUBLIC LICENSE Version 3"

    res_mit = auditor.audit_license(mit_license)
    assert res_mit["is_compliant"] is True

    res_gpl = auditor.audit_license(gpl_license)
    assert res_gpl["is_compliant"] is False
    assert res_gpl["has_copyleft_contamination"] is True


def test_auditor_missing_path_vetoes_release(tmp_path):
    auditor = SovereigntyAndSecretAuditor()
    missing = str(tmp_path / "does_not_exist")

    res = auditor.audit_file_or_directory(missing)
    assert res["release_veto"] is True
    assert res["files_scanned"] == 0
    assert any("Path not found" in r for r in res["veto_reasons"])


def test_cli_audit_missing_path_exits_nonzero(tmp_path, monkeypatch, capsys):
    from autonomous_swarm_cbf.cli import main

    missing = str(tmp_path / "does_not_exist")
    monkeypatch.setattr("sys.argv", ["swarm-cbf", "audit", "--path", missing])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "CLEARED" not in out
    assert "Path not found" in out


PROVENANCE_HEADER = (
    '"""Module.\n\nAuthor: Lakshitha Dananjaya (devsoniclk)\n'
    "Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>\n"
    '"""\n'
)


def test_audit_skips_virtualenvs_vcs_and_caches(tmp_path):
    """Third party code in a checkout's virtualenv is not the project's source."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(PROVENANCE_HEADER)
    for rel in (
        ".venv/lib/site.py",
        "my-env/lib/site.py",
        ".git/hooks/hook.py",
        "pkg/__pycache__/mod.py",
        "web/node_modules/dep/index.py",
        ".tox/py/lib.py",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n")
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (tmp_path / "my-env" / "pyvenv.cfg").write_text("home = /usr/bin\n")

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(tmp_path))

    assert res["provenance_violations"] == []
    assert res["release_veto"] is False
    assert res["files_scanned"] == 1


def test_audit_still_scans_ordinary_subdirectories(tmp_path):
    (tmp_path / "env_tools").mkdir()
    (tmp_path / "env_tools" / "keys.py").write_text(
        PROVENANCE_HEADER + 'api_key = "sk-12345678901234567890123456789012"\n'
    )

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(tmp_path))

    assert res["release_veto"] is True
    assert res["files_scanned"] == 1
    assert res["secret_findings"]


def test_audit_scans_a_skipped_directory_when_it_is_the_target(tmp_path):
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (venv / "site.py").write_text("x = 1\n")

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(venv))

    # site.py and pyvenv.cfg
    assert res["files_scanned"] == 2
    assert res["release_veto"] is True


@pytest.mark.parametrize("name", [".env", "config.json", "settings.ini", "id_rsa", "deploy.sh"])
def test_audit_finds_secrets_in_any_text_file(tmp_path, name):
    """Secrets live in .env, .json and key files as often as in source."""
    (tmp_path / name).write_text('token = "ghp_' + "a" * 36 + '"\n')

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(tmp_path))

    assert res["release_veto"] is True
    assert res["secret_findings"]
    assert res["secret_findings"][0]["file"].endswith(name)
    # Provenance is still only required of Python source.
    assert res["provenance_violations"] == []


def test_audit_skips_binary_files_in_a_directory(tmp_path):
    (tmp_path / "mod.py").write_text(PROVENANCE_HEADER)
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(tmp_path))

    assert res["files_scanned"] == 1
    assert res["release_veto"] is False


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_audit_skips_named_pipes_and_dangling_links(tmp_path):
    """Opening a FIFO would block the audit, and a dangling link cannot be opened at all."""
    (tmp_path / "mod.py").write_text(PROVENANCE_HEADER)
    os.mkfifo(tmp_path / "pipe")
    os.symlink(tmp_path / "missing.py", tmp_path / "dangling.py")

    res = SovereigntyAndSecretAuditor().audit_file_or_directory(str(tmp_path))

    assert res["files_scanned"] == 1
    assert res["release_veto"] is False
