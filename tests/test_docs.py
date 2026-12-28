"""The README's Python runs as printed, in order, and says what the text around it says."""

import re
import runpy
import shlex
from pathlib import Path

import pytest

from edgecem.cli import _parser

ROOT = Path(__file__).parent.parent
BLOCKS = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(), re.DOTALL)


def run_block(n, folder):
    script = folder / "readme.py"
    script.write_text(BLOCKS[n])
    return runpy.run_path(str(script))


def test_first_example(tmp_path, capsys):
    run_block(0, tmp_path)
    assert len(capsys.readouterr().out.splitlines()) >= 3


def test_planner_example(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    names = run_block(1, tmp_path)
    out = capsys.readouterr().out
    assert "physical optics" in out
    assert out.strip().endswith("ok")
    plan, problem = names["plan"], names["problem"]
    tight = plan({**problem, "accuracy_db": 0.5})
    assert "together with the array" in tight.choice.solvers["platform"].name
    assert not plan({**problem, "accuracy_db": 0.1}).feasible


def test_commands_in_the_readme_exist():
    text = (ROOT / "README.md").read_text()
    shell = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.DOTALL))
    lines = [line for line in shell.splitlines() if line.startswith("edgecem ")]
    assert len(lines) >= 5
    for line in lines:
        words = shlex.split(line.split(">")[0], comments=True)[1:]
        assert _parser().parse_args(words).command == words[0]


@pytest.mark.parametrize("page", ["README.md", "docs/review-brief.md"])
def test_files_named_in_the_docs_exist(page):
    text = (ROOT / page).read_text()
    named = re.findall(r"EdgeCEM/(?:blob/|tree/)?main/([\w./-]+)", text)
    named += re.findall(r"`((?:src|tests|scripts|docs|examples)/[\w./-]+)`", text)
    assert named
    for path in named:
        assert (ROOT / path).exists(), path
