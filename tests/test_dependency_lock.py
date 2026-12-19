"""The image installs exactly what uv.lock pins.

pyproject.toml declares the ranges, uv.lock resolves them, and
`app/requirements.lock` is its `uv export` (with hashes) because the image's
build context is `app/`. CI fails when the export is stale (`make lock-check`);
these tests pin the properties that keep it meaningful.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
LOCK = APP / "requirements.lock"
DOCKERFILE = APP / "Dockerfile-batch"


def _normalize(name: str) -> str:
    """PEP 503 name normalization, so Pillow/pillow and _/- compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked() -> dict[str, str]:
    """Package -> requirement line, for every entry of the exported lock."""
    found = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)==(\S+)", line)
        if match:
            found[_normalize(match.group(1))] = line
    return found


def _declared() -> list[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = []
    for requirement in project["project"]["dependencies"]:
        match = re.match(r"^([A-Za-z0-9._-]+)", requirement)
        assert match, requirement
        names.append(_normalize(match.group(1)))
    return names


class TestTheExportedLock:
    def test_every_runtime_dependency_is_locked(self):
        missing = sorted(set(_declared()) - set(_locked()))
        assert not missing, f"declared but not exported: {missing} (run `make lock`)"

    def test_every_entry_is_pinned_and_hashed(self):
        text = LOCK.read_text(encoding="utf-8")
        entries = re.split(r"\n(?=[A-Za-z0-9])", text.strip())
        assert entries
        for entry in entries:
            assert "==" in entry and "--hash=sha256:" in entry, entry[:80]

    def test_dev_and_infra_tools_stay_out_of_the_image(self):
        locked = _locked()
        for tool in ("pytest", "ruff", "mypy", "aws-cdk-lib", "import-linter"):
            assert tool not in locked, f"{tool} would ship in the image"


class TestTheDockerfile:
    def test_pip_installs_only_the_hashed_lock(self):
        # Join continuation lines, so a wrapped RUN reads as one command.
        body = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
        installs = re.findall(r"pip install[^\n]*", body)
        assert installs, "Dockerfile-batch installs nothing?"
        for install in installs:
            assert "-r requirements.lock" in install, install
            assert "--require-hashes" in install, install

    def test_the_lock_is_copied_into_the_build(self):
        body = DOCKERFILE.read_text(encoding="utf-8")
        assert re.search(r"^COPY [^\n]*requirements\.lock", body, re.M)

    @pytest.mark.parametrize(
        "line",
        [
            ln
            for ln in DOCKERFILE.read_text(encoding="utf-8").splitlines()
            if ln.startswith("FROM ")
        ],
    )
    def test_base_image_is_digest_pinned(self, line):
        assert "@sha256:" in line, f"unpinned base image: {line}"


class TestCiRunsTheMakefileGate:
    """`make check` is the gate a laptop runs; CI runs its targets one by one so
    each has its own step name. A target added to one list and not the other
    would make the two gates differ."""

    def test_every_check_target_is_a_ci_step(self):
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        [deps] = re.findall(r"^check:(.*)$", makefile, re.M)
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        steps = set(re.findall(r"run: make ([\w-]+)", ci))
        assert set(deps.split()) <= steps, set(deps.split()) - steps
