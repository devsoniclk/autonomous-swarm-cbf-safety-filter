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
