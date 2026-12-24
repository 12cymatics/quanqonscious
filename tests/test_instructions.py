from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

REQUIREMENTS_BYTES = 1411
REQUIREMENTS_SHA256 = "831e1ff3e07eb0453c1e11fdabb4cd5d752074ad7f447c71202c27dde92aff02"

SENTENCE = ("The rest of the instructions are in `AGENTS.md`, in the root of this repository. "
            "Read it before you start.")

POINTERS = {
    "CLAUDE.md": "@AGENTS.md",
    "GEMINI.md": "@./AGENTS.md",
    "agent.md": SENTENCE,
    "CONVENTIONS.md": SENTENCE,
    ".cursorrules": SENTENCE,
    ".windsurfrules": SENTENCE,
    ".clinerules": SENTENCE,
    ".roorules": SENTENCE,
    ".augment-guidelines": SENTENCE,
    ".junie/guidelines.md": SENTENCE,
    ".github/copilot-instructions.md": SENTENCE,
    ".continue/rules/requirements.md": SENTENCE,
    ".amazonq/rules/requirements.md": SENTENCE,
    ".kiro/steering/requirements.md": SENTENCE,
}

INSTRUCTION_FILE = re.compile(
    r"(^|/)(agents?(\.override)?\.md|claude(\.local)?\.md|gemini\.md|conventions\.md|skill\.md"
    r"|copilot-instructions\.md|[^/]*collaboration[^/]*|\.(cursor|windsurf|cline|roo)rules)$"
    r"|(^|/)\.(augment|augment-guidelines|junie|kiro|continue|amazonq|cursor|windsurf|clinerules|roo)(/|$)"
    r"|(^|/)\.claude/|(^|/)\.github/(instructions|prompts|chatmodes|agents)/",
    re.IGNORECASE)

LONGEST = 120

SOLD = ("cymatic.html", "vedic_v18.51.1_exact_phi.html", "faraday/", "faraday-cell/", "dns/", "product/")
OPEN_SOURCE = re.compile(r"SPDX-License-Identifier|Licensed under|(MIT|ISC|BSD|Apache) Licen[cs]e", re.IGNORECASE)


def tracked() -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files"],
                         capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if (REPO / p).is_file()]


def agents() -> str:
    return (REPO / "AGENTS.md").read_text(encoding="utf-8")


def test_every_instruction_file_opens_with_the_requirements_word_for_word():
    for name in ("AGENTS.md", *POINTERS):
        opening = (REPO / name).read_bytes()[:REQUIREMENTS_BYTES]
        assert hashlib.sha256(opening).hexdigest() == REQUIREMENTS_SHA256, (
            f"{name} does not open with the requirements word for word")


def test_every_other_instruction_file_only_points_at_agents_md():
    for name, pointer in POINTERS.items():
        rest = (REPO / name).read_bytes()[REQUIREMENTS_BYTES:].decode("utf-8")
        assert rest == f"\n{pointer}\n", f"{name} says something of its own: {rest.strip()[:80]!r}"


def test_no_other_file_gives_instructions():
    extra = [p for p in tracked()
             if INSTRUCTION_FILE.search(p) and p != "AGENTS.md" and p not in POINTERS]
    assert not extra, f"instructions belong in AGENTS.md, not in {extra}"


def test_agents_md_stays_short_enough_to_be_read():
    lines = agents().splitlines()
    assert len(lines) <= LONGEST, f"AGENTS.md has {len(lines)} lines; reference data goes in docs/"


def test_every_file_and_command_agents_md_names_is_here():
    here = set(tracked())
    folders = {str(parent) for p in here for parent in Path(p).parents}
    for quoted in re.findall(r"`([^`\n]+)`", agents()):
        words = quoted.split()
        path = words[1] if words[0] in ("node", "python3") else words[0]
        if "/" in path or "." in path:
            assert path in here or path.rstrip("/") in folders, f"AGENTS.md names {quoted}"


def test_aider_reads_agents_md():
    assert (REPO / ".aider.conf.yml").read_text(encoding="utf-8") == "read:\n  - AGENTS.md\n"


def test_no_open_source_licence_covers_what_is_sold():
    package = json.loads((REPO / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((REPO / "package-lock.json").read_text(encoding="utf-8"))["packages"][""]
    assert package["license"] == lock["license"] == "SEE LICENSE IN LICENSE.txt"
    assert package["private"] is True
    sold = [p for p in tracked() if p.startswith(SOLD)]
    assert len(sold) > len(SOLD), f"only {sold} found"
    marked = [p for p in sold if OPEN_SOURCE.search((REPO / p).read_bytes().decode("utf-8", "replace"))]
    assert not marked, f"an open-source licence is stated in {marked}"


def test_no_workflow_is_empty():
    empty = [p for p in tracked() if p.startswith(".github/workflows/")
             and not (REPO / p).read_text(encoding="utf-8").strip()]
    assert not empty, f"GitHub marks every push as failed for {empty}"


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ✓ {name}")
            except AssertionError as exc:
                failures += 1
                print(f"  ✗ {name}\n      {exc}")
    print(f"\n{'FAILED' if failures else 'OK'}: {failures} failure(s)")
    sys.exit(1 if failures else 0)
