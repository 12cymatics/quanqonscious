from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), *args],
                         capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line.strip()]


DOCS: tuple[str, ...] = tuple(
    d for d in sorted(_git("ls-files", "*.md")) if not d.startswith("vedic_trainer/"))

NOT_HERE = {
    "chladni.py":
        "docs/RESEARCH_LINEAGE.md names it as part of a repository that is not used here",
    "cad_build/data/master_parameters.json":
        "README_11STRING_22EDO_FREECAD.md names it as an output of its generator",
    "formalization.yaml":
        "CODEX_OPENAI_MATH.md names the catalogue format of openai/math",
    "_SUCCESS.json":
        "scripts/FARADAY-NS-CLOUD-GPU.md names the marker a worker writes to cloud storage",
    "child-issued.json":
        "tools/verified-agent-gate-v3/README.md names a file its own command writes",
    "lean/build-artifacts.json":
        "tools/verified-agent-gate-v3/THIRD_PARTY_NOTICES.md names a record in the separate ZIP",
    "lean/toolchain-provenance.json":
        "tools/verified-agent-gate-v3/THIRD_PARTY_NOTICES.md names a record in the separate ZIP",
}

GENERATED = {
    "faraday-cell-standalone.html": "node faraday/build-standalone.mjs",
}

_PATH = re.compile(r"`([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|json|yaml|yml|jsonl|"
                   r"sh|html|txt|md|hpp|cpp|ipynb|toml|cfg|jl|adoc|mjs|js))`")

TRACKED = frozenset(p for p in _git("ls-files") if (REPO / p).is_file())
DIRS = {str(parent) for t in TRACKED for parent in Path(t).parents if str(parent) != "."}
KNOWN = TRACKED | DIRS

BY_NAME: dict[str, list[str]] = {}
for _t in TRACKED:
    BY_NAME.setdefault(Path(_t).name, []).append(_t)

_PACKAGE = json.loads((REPO / "faraday-cell/package.json").read_text(encoding="utf-8"))
EXPORTED = {_PACKAGE["name"] + key[1:] for key in _PACKAGE["exports"]}


def cited(doc: str) -> set[str]:
    return set(_PATH.findall((REPO / doc).read_text(encoding="utf-8", errors="replace")))


def resolves(citation: str, doc: str) -> bool:
    if citation in KNOWN or citation in EXPORTED:
        return True
    if (Path(doc).parent / citation).as_posix() in KNOWN:
        return True
    named = BY_NAME.get(Path(citation).name, ())
    return len({(REPO / path).read_bytes() for path in named}) == 1


def dead_pointers() -> list[str]:
    return sorted(f"{d}: {c}" for d in DOCS for c in cited(d)
                  if c not in NOT_HERE and c not in GENERATED and not resolves(c, d))


def test_there_are_documents_and_citations_to_check():
    assert len(DOCS) >= 20, f"only {len(DOCS)} documents found"
    total = sum(len(cited(d)) for d in DOCS)
    assert total >= 50, f"only {total} citations found"


def test_no_document_points_at_something_that_is_not_there():
    dead = dead_pointers()
    assert not dead, "documents name files that are not here:\n  " + "\n  ".join(dead)


def test_every_file_listed_as_not_here_is_named_somewhere_and_is_absent():
    named = {c for d in DOCS for c in cited(d)}
    assert not set(NOT_HERE) - named, f"no document names {sorted(set(NOT_HERE) - named)}"
    present = sorted(p for p in NOT_HERE if p in KNOWN or (REPO / p).exists())
    assert not present, f"these are here after all: {present}"


def _ignored(path: str) -> bool:
    return subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", path],
                          capture_output=True).returncode == 0


def test_every_generated_file_is_named_ignored_and_has_a_command():
    named = {c for d in DOCS for c in cited(d)}
    for path, command in GENERATED.items():
        assert path in named, f"no document names {path}"
        assert path not in TRACKED, f"{path} is generated and committed"
        assert _ignored(path), f"nothing in .gitignore covers {path}"
        assert command.split()[-1] in TRACKED, f"{command} names a script that is not here"


CITATION = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?:py|hpp|cpp|lean|js)):(\d+)-(\d+)`"
)
DEFINITION = re.compile(r"^(?:class|def)\s+(\w+)")


def _cited_ranges(doc: str):
    heading = ""
    for line in (REPO / doc).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("#"):
            heading = line
        for path, start, end in CITATION.findall(line):
            yield path, int(start), int(end), heading


def test_line_range_citations_point_at_what_they_name():
    problems = []
    checked = 0
    for doc in DOCS:
        for path, start, end, heading in _cited_ranges(doc):
            target = REPO / path
            if not target.exists():
                problems.append(f"{doc}: {path} is not here")
                continue
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            if not 1 <= start <= end <= len(lines):
                problems.append(f"{doc}: {path}:{start}-{end} is outside its {len(lines)} lines")
                continue
            checked += 1
            match = DEFINITION.match(lines[start - 1])
            if match is None:
                problems.append(f"{doc}: {path}:{start} is {lines[start - 1].strip()[:60]!r}")
                continue
            named = [w for w in re.findall(r"\w+", heading)
                     if re.search(rf"^(?:class|def)\s+{re.escape(w)}\b", "\n".join(lines), re.M)]
            if named and match.group(1) not in named:
                problems.append(f"{doc}: {path}:{start} defines {match.group(1)}, "
                                f"but the heading names {' / '.join(named)}")
    assert checked, "no line-range citations were checked"
    assert not problems, "line-range citations point elsewhere:\n  " + "\n  ".join(problems)


def test_the_colab_guide_names_the_commits_the_notebooks_open():
    guide = (REPO / "scripts/FARADAY-NS-CLOUD-GPU.md").read_text(encoding="utf-8")
    linked = set(re.findall(r"/quanqonscious/commit/([0-9a-f]{40})", guide))
    opened = {commit for path in (REPO / "notebooks").glob("faraday_ns_*.ipynb")
              for commit in re.findall(r'SOURCE_REF = \\"([0-9a-f]{40})', path.read_text(encoding="utf-8"))}
    assert len(opened) == 2, f"the notebooks open {sorted(opened)}"
    assert linked == opened, f"the guide links {sorted(linked)}, the notebooks open {sorted(opened)}"


def test_the_tracked_set_was_read():
    assert len(TRACKED) > 100, f"git ls-files returned {len(TRACKED)} paths"


def test_the_instruction_files_are_among_the_documents():
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "CONVENTIONS.md", "agent.md"):
        assert name in DOCS, f"{name} is outside this check"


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
