"""Write the pages that the browser tests in web/e2e open. Nothing is solved.

uv run python scripts/e2e_pages.py    # after 'pnpm build' in web/
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from edgecem.report import embed, viewer, write_explore

WEB = Path(__file__).resolve().parent.parent / "web"
PAGES = WEB / "e2e" / "pages"
FAULT = "power is not conserved (made up for this test)"


def main() -> None:
    """A good run, a dish on a gimbal, a run that failed a check, a bare run, and Explore alone."""
    PAGES.mkdir(exist_ok=True)
    good = json.loads((WEB / "test" / "fixture.json").read_text())["payload"]
    gimbal = json.loads((WEB / "test" / "gimbal.json").read_text())["payload"]
    gallery = json.loads((WEB.parent / "src/edgecem/web/gallery.json").read_text())
    good["explore"] = gallery["explore"]
    good["blobs"]["explore"] = gallery["blob"]
    suspect = copy.deepcopy(good)
    suspect["explore"] = None
    suspect["run"]["view"].update(
        status="suspect", label=f"do not rely on this: {FAULT}", failed_checks=[FAULT]
    )
    bare = copy.deepcopy(suspect)
    view = bare["run"]["view"]
    view.update(status="ok", label="checks passed", failed_checks=[], wall=None)
    view["meshes"]["radome"] = None
    for at in view["frequencies"]:
        at["planes"], at["wall_maps"] = [], []
        del at["patterns"]["covered"]
    for result in bare["run"]["summary"]["results"]:
        result.pop("radome_effect", None)
    for name, data in (
        ("run", good),
        ("gimbal", gimbal),
        ("suspect", suspect),
        ("bare", bare),
    ):
        (PAGES / f"{name}.html").write_text(embed(viewer(), data), encoding="utf-8")
    write_explore(PAGES / "explore.html")


if __name__ == "__main__":
    main()
