"""Section 10 Codebase Security, Sovereign Provenance & Secret Auditor.

Author: Lakshitha Dananjaya (devsoniclk)
Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>
"""

from __future__ import annotations

import os
import re
from re import Pattern
from typing import Any, ClassVar


class SovereigntyAndSecretAuditor:
    """Security auditor validating sovereign provenance, permissive licensing, and zero secrets."""

    MANDATORY_AUTHOR = "Lakshitha Dananjaya"
    MANDATORY_ORG = "devsoniclk"
    MANDATORY_TRAILER = (
        "Co-authored-by: OpenBot <335604065+openbotgit[bot]@users.noreply.github.com>"
    )

    SECRET_PATTERNS: ClassVar[dict[str, Pattern]] = {
        "Private Key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        "Generic Secret Assignment": re.compile(
            r"""(?i)(?:api_key|secret_key|private_key|token|auth_token)\s*=\s*['\"][A-Za-z0-9_\-]{20,}['\"]"""
        ),
        "AWS Access Key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "GitHub Token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{36,}\b"),
        "OpenAI API Key": re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"),
    }

    # Directories that hold tooling or third party code rather than the
    # project's own source. Virtualenvs are recognised by their pyvenv.cfg, so
    # one is skipped whatever it is called.
    SKIPPED_DIRS: ClassVar[frozenset[str]] = frozenset(
        {
            ".git",
            ".hg",
            ".svn",
            "__pycache__",
            ".mypy_cache",
            ".pytest_cache",
            ".ruff_cache",
            ".tox",
            ".nox",
            "node_modules",
        }
    )

    COPYLEFT_PATTERNS: ClassVar[list[Pattern]] = [
        re.compile(r"(?i)\bGNU GENERAL PUBLIC LICENSE\b"),
        re.compile(r"(?i)\bGPLv[23]\b"),
        re.compile(r"(?i)\bAGPL\b"),
    ]

    @classmethod
    def audit_secrets(cls, text: str) -> list[dict[str, str]]:
        findings = []
        for leak_type, pattern in cls.SECRET_PATTERNS.items():
            matches = pattern.findall(text)
            for m in matches:
                val = m if isinstance(m, str) else m[0]
                obfuscated = val[:4] + "*" * (len(val) - 8) + val[-4:] if len(val) > 8 else "***"
                findings.append({"type": leak_type, "severity": "CRITICAL", "matched": obfuscated})
        return findings

    @classmethod
    def audit_license(cls, license_text: str) -> dict[str, Any]:
        has_copyleft = any(p.search(license_text) for p in cls.COPYLEFT_PATTERNS)
        is_permissive = bool(
            re.search(
                r"(?i)\b(MIT License|Apache License, Version 2\.0|Apache-2\.0)\b", license_text
            )
        )
        return {
            "is_compliant": is_permissive and not has_copyleft,
            "has_copyleft_contamination": has_copyleft,
            "is_permissive": is_permissive,
            "verdict": "VETO_COPYLEFT_CONTAMINATION"
            if has_copyleft
            else ("PASS" if is_permissive else "WARNING_UNKNOWN_LICENSE"),
        }

    @classmethod
    def audit_provenance(cls, content: str) -> dict[str, Any]:
        has_author = (cls.MANDATORY_AUTHOR in content) or (cls.MANDATORY_ORG in content)
        has_trailer = cls.MANDATORY_TRAILER in content
        return {
            "has_sovereign_author": has_author,
            "has_openbot_trailer": has_trailer,
            "is_compliant": has_author and has_trailer,
            "verdict": "PASS" if (has_author and has_trailer) else "VETO_MISSING_PROVENANCE",
        }

    def audit_file_or_directory(self, target_path: str) -> dict[str, Any]:
        """Run full security suite over file or directory."""
        if not os.path.exists(target_path):
            # A path that does not exist scanned nothing, so it must not clear a
            # release: a typo in a CI step would otherwise pass the gate.
            return {
                "target": target_path,
                "error": f"Path not found: {target_path}",
                "passed": False,
                "files_scanned": 0,
                "secret_findings": [],
                "provenance_violations": [],
                "release_veto": True,
                "veto_reasons": [f"Path not found: {target_path}"],
            }

        results = {
            "target": target_path,
            "files_scanned": 0,
            "secret_findings": [],
            "provenance_violations": [],
            "release_veto": False,
            "veto_reasons": [],
        }

        files_to_scan = []
        walked = os.path.isdir(target_path)
        if walked:
            for root, dirs, files in os.walk(target_path):
                # Prune in place so os.walk never descends into them. Only
                # subdirectories are pruned: an explicit target is always scanned.
                dirs[:] = [
                    d
                    for d in dirs
                    if d not in self.SKIPPED_DIRS
                    and not os.path.isfile(os.path.join(root, d, "pyvenv.cfg"))
                ]
                # Secrets leak into .env, .json, .ini, key files and files with
                # no extension at all, so every regular file is a candidate.
                # Pipes and sockets are left alone, since opening one can block.
                for f in files:
                    fp = os.path.join(root, f)
                    if os.path.isfile(fp):
                        files_to_scan.append(fp)
        else:
            files_to_scan.append(target_path)

        for fp in files_to_scan:
            with open(fp, "rb") as f:
                head = f.read(8192)
                # A NUL byte near the start marks a binary file (an image, a
                # compiled module, a coverage database), which no pattern applies
                # to. A file named explicitly as the target is always read.
                if walked and b"\0" in head:
                    continue
                content = (head + f.read()).decode("utf-8", errors="ignore")
            results["files_scanned"] += 1

            sec = self.audit_secrets(content)
            if sec:
                results["secret_findings"].extend([{"file": fp, **s} for s in sec])
                results["release_veto"] = True
                results["veto_reasons"].append(f"Secret detected in {fp}")

            if fp.endswith(".py"):
                prov = self.audit_provenance(content)
                if not prov["is_compliant"]:
                    results["provenance_violations"].append(fp)
                    results["release_veto"] = True
                    results["veto_reasons"].append(f"Provenance missing in {fp}")

        return results
