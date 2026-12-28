"""The README's Python runs as printed, in order, and says what the text around it says."""

import json
import re
import runpy
import shlex
from pathlib import Path

import pytest

from edgecem import planner
from edgecem.cli import _parser
from edgecem.tools import EXAMPLE_APERTURE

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


TUTORIALS = ["docs/tutorials/nose_radome.md", "docs/tutorials/import_near_field.md"]


@pytest.mark.parametrize(
    ("page", "least"), [("README.md", 5), (TUTORIALS[0], 5), (TUTORIALS[1], 1)]
)
def test_commands_in_the_docs_exist(page, least):
    text = (ROOT / page).read_text()
    shell = "\n".join(re.findall(r"```bash\n(.*?)```", text, re.DOTALL))
    lines = [line for line in shell.splitlines() if line.startswith("edgecem ")]
    assert len(lines) >= least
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


def test_links_between_the_docs_lead_somewhere():
    pages = [*(ROOT / "docs").glob("*.md"), *(ROOT / "docs/tutorials").glob("*.md")]
    assert len(pages) >= 5
    for page in pages:
        for link in re.findall(r"\]\((?!https?:)([^)#]+)", page.read_text()):
            assert (page.parent / link).exists(), (page.name, link)


def test_the_tutorial_on_importing_an_antenna_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    text = (ROOT / TUTORIALS[1]).read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    assert len(blocks) == 3
    script = tmp_path / "tutorial.py"
    script.write_text("\n".join(blocks))
    runpy.run_path(str(script))
    out = capsys.readouterr().out
    assert "exp(-j omega t)" in out
    assert "checks passed" in out
    losses = [float(line.split()[1]) for line in out.splitlines()[-2:]]
    assert all(0 < x < 0.5 for x in losses)


def test_the_tutorial_on_the_nose_says_what_the_planner_says():
    """Its table is checked by hand against a run; its refusals are quick to check here."""
    text = (ROOT / TUTORIALS[0]).read_text()
    assert planner.plan(EXAMPLE_APERTURE).to_dict()["chosen"]["expected_error_db"] == 0.4
    assert "0.4 dB in all" in text
    assert not planner.plan(EXAMPLE_APERTURE | {"accuracy_db": 0.3}).feasible
    layer = json.loads(re.search(r"```json\n(.*?)```", text, re.DOTALL)[1])
    solid = EXAMPLE_APERTURE | {"radome": EXAMPLE_APERTURE["radome"] | {"layers": [layer]}}
    plan = planner.plan(solid)
    assert not plan.feasible
    reasons = " ".join(r for c in plan.rejected for r in c.objections)
    assert "the wall reflects" in reasons
    assert "1 dB" in reasons


@pytest.mark.slow
def test_the_table_in_the_tutorial_on_the_nose():
    text = (ROOT / TUTORIALS[0]).read_text()
    rows = re.findall(r"^\| (\d+)° \| (.+?) \| (.+?) \| (.+?) \|$", text, re.MULTILINE)
    want = [[float(x.replace("−", "-")) for x in row] for row in rows]
    scan = {"theta_deg": [0, 20, 40], "phi_deg": [0]}
    result = planner.run(EXAMPLE_APERTURE | {"scan": scan}).summary["results"][0]
    keys = ("theta_deg", "insertion_loss_db", "null_shift_deg", "null_shift_error_deg")
    got = [[round(r[k], 2) for k in keys] for r in result["radome_effect"][0]["scan"]]
    assert got == want
