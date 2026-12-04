"""Lightweight repository integrity checks for local development and GitHub Actions CI.

Validates:
1. Relative Markdown links and heading anchors across README.md, community docs, and docs/.
2. Mermaid diagram blocks for non-empty headers and balanced double quotes.
3. YAML syntax for .github/ISSUE_TEMPLATE/*.yml and .github/workflows/*.yml (if PyYAML is installed).
4. Python syntax compilation across all .py files in the repository.
"""

from __future__ import annotations

import os
import py_compile
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def extract_anchors(markdown_text: str) -> set[str]:
    """Compute GitHub-style heading anchors from Markdown text."""
    anchors: set[str] = set()
    in_code = False
    for line in markdown_text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        match = re.match(r"^#{1,6}\s+(.*)$", line)
        if match:
            title = match.group(1).strip().lower()
            slug = re.sub(r"[^\w\s-]", "", title)
            slug = slug.replace(" ", "-")
            anchors.add(slug)
    return anchors


def collect_markdown_files() -> list[Path]:
    """Collect root community Markdown files and all files under docs/."""
    candidates = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "CODE_OF_CONDUCT.md",
        ROOT / "SECURITY.md",
        ROOT / "CHANGELOG.md",
        ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
        ROOT / ".github" / "RELEASE_TEMPLATE.md",
    ]
    docs_dir = ROOT / "docs"
    if docs_dir.exists():
        candidates.extend(sorted(docs_dir.rglob("*.md")))
    return [p for p in candidates if p.exists()]


def validate_markdown_and_mermaid(md_files: list[Path]) -> tuple[int, list[str], int]:
    """Validate relative links, heading anchors, and Mermaid blocks."""
    anchor_cache = {
        p.resolve(): extract_anchors(p.read_text(encoding="utf-8"))
        for p in md_files
    }

    errors: list[str] = []
    links_checked = 0
    mermaid_checked = 0

    for md_path in md_files:
        rel_doc = md_path.relative_to(ROOT).as_posix()
        text = md_path.read_text(encoding="utf-8")

        for idx, m_block in enumerate(re.finditer(r"```mermaid\r?\n([\s\S]*?)```", text), 1):
            mermaid_checked += 1
            body = m_block.group(1).strip()
            if not body:
                errors.append(f"{rel_doc}: empty mermaid block #{idx}")
                continue
            if body.count('"') % 2 != 0:
                errors.append(f"{rel_doc}: unbalanced quotes in mermaid block #{idx}")

        text_no_code = re.sub(r"```[\s\S]*?```", "", text)
        text_no_code = re.sub(r"`[^`]+`", "", text_no_code)

        for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text_no_code):
            target = match.group(1).strip()
            links_checked += 1
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                anc = target[1:]
                if anc not in anchor_cache[md_path.resolve()]:
                    errors.append(f"{rel_doc}: missing local anchor '{target}'")
                continue

            path_part, _, anc_part = target.partition("#")
            decoded = urllib.parse.unquote(path_part)
            resolved = (md_path.parent / decoded).resolve()
            if not resolved.exists():
                errors.append(f"{rel_doc}: broken relative link '{target}'")
                continue
            if anc_part and resolved in anchor_cache:
                if anc_part not in anchor_cache[resolved]:
                    errors.append(f"{rel_doc}: missing anchor '#{anc_part}' in '{decoded}'")

    return links_checked, errors, mermaid_checked


def validate_yaml() -> tuple[int, list[str], bool]:
    """Validate YAML files under .github/ if PyYAML is installed."""
    yml_files = sorted((ROOT / ".github").rglob("*.yml")) + sorted((ROOT / ".github").rglob("*.yaml"))
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return len(yml_files), [], False

    errors: list[str] = []
    for yml in yml_files:
        try:
            yaml.safe_load(yml.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{yml.relative_to(ROOT).as_posix()}: {exc}")
    return len(yml_files), errors, True


def validate_python() -> tuple[int, list[str]]:
    """Compile-check all Python files in the repository."""
    py_files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in {".git", ".venv", "venv", "__pycache__"}]
        for name in filenames:
            if name.endswith(".py"):
                py_files.append(Path(dirpath) / name)

    errors: list[str] = []
    for py_path in sorted(py_files):
        try:
            py_compile.compile(str(py_path), doraise=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{py_path.relative_to(ROOT).as_posix()}: {exc}")
    return len(py_files), errors


def validate_requirements() -> tuple[int, list[str]]:
    """Verify presence and consistency of root and deployment requirements files."""
    req_files = sorted(ROOT.glob("requirements.txt")) + sorted(
        (ROOT / "skin cancer deploy web page").rglob("requirements.txt")
    )
    errors: list[str] = []
    if not (ROOT / "LICENSE").exists():
        errors.append("Root LICENSE file is missing.")
    else:
        lic_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        if "Apache License" not in lic_text or "Version 2.0" not in lic_text:
            errors.append("Root LICENSE does not contain Apache License 2.0 header.")
        if "Copyright 2026 Kshama Mishra" not in lic_text:
            errors.append("Root LICENSE is missing 'Copyright 2026 Kshama Mishra'.")
    if not (ROOT / "NOTICE").exists():
        errors.append("Root NOTICE file is missing.")
    if not (ROOT / "requirements.txt").exists():
        errors.append("Root requirements.txt file is missing.")

    for req_path in req_files:
        rel = req_path.relative_to(ROOT).as_posix()
        lines = req_path.read_text(encoding="utf-8").splitlines()
        packages = [
            ln.strip() for ln in lines
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not packages:
            errors.append(f"{rel}: no package entries found")
            continue
        if rel.startswith("skin cancer deploy web page/") and any(
            pkg.lower().startswith("torch") for pkg in packages
        ):
            if not any(pkg.lower().startswith("numpy") for pkg in packages):
                errors.append(f"{rel}: missing explicit numpy constraint alongside torch")

    return len(req_files), errors


def main() -> int:
    md_files = collect_markdown_files()
    links_checked, md_errors, mermaid_checked = validate_markdown_and_mermaid(md_files)
    yml_count, yml_errors, yaml_ran = validate_yaml()
    py_count, py_errors = validate_python()
    req_count, req_errors = validate_requirements()

    print(f"Markdown files checked: {len(md_files)} | Links checked: {links_checked} | Mermaid blocks: {mermaid_checked}")
    if yaml_ran:
        print(f"YAML files validated: {yml_count}")
    else:
        print(f"YAML files found: {yml_count} (skipped: PyYAML not installed)")
    print(f"Python files syntax-checked: {py_count}")
    print(f"Requirements files checked: {req_count}")

    all_errors = md_errors + yml_errors + py_errors + req_errors
    if all_errors:
        print("\nValidation failures:")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
