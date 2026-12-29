# EdgeCEM

Method of moments, physical optics and a coupled radome model for finite and installed arrays.
Read `docs/design.md` before changing a solver and `docs/validation.md` for what is known about
its accuracy.

## Commands

```bash
uv sync --all-extras --group dev
uv run pytest -m "not slow"      # quick
uv run pytest                    # everything
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run python scripts/validation_report.py    # rewrites docs/validation.md
uv run edgecem example | uv run edgecem run - --out run --fields    # then: edgecem render run
cd web && pnpm install && pnpm lint && pnpm test && pnpm build     # viewer, needed by edgecem report
uv run python scripts/e2e_pages.py && (cd web && EDGECEM=../.venv/bin/edgecem pnpm e2e)    # browser tests
uv run python scripts/build_gallery.py       # Explore radomes, after a change to the radome model; 1 h
```

`.venv` is a symlink to `~/.venvs/edgecem`: virtual environments break inside iCloud folders.

## Rules

- Conventions are fixed: `exp(+jωt)`, SI, peak phasors, radians inside, far field in volts with
  phase at the global origin. Each adapter in `interop/` converts for its consumer.
- Numbers in the docs and in `planner.Method` come from `scripts/validation_report.py` or a named
  test. Change the code, rerun, then change the number. Never loosen a tolerance to pass.
- A solver used outside the range it was checked in must warn, and the planner must refuse it.
- Every picture and view of a run carries its status, expected error and "approximate" label. Near
  fields are NaN where there is none to trust; never fill or interpolate them.
- `cover` (arrays) and `cover_fixed` (dishes, imported near fields) use different wall models. A change to
  one must leave the other's results alone unless that is the point of it.
- Reciprocity and power balance of the MoM hold by construction. Do not present them as accuracy.
- `gmsh` and `necpp` are GPL: optional extra and test tool only, never core dependencies.
- Warnings are errors in tests. Refine the mesh or catch the specific warning.
- The repository is public. `*.local.md` files stay out of git.

## Traps

- gmsh writes wrong lengths after importing a STEP file in metres in the same process, so
  `cad.py` runs each import in a child process.
- Planning runs beside a solution in the MCP server, and two threads in parallel Numba code abort the
  process. Nothing that `planner.plan` calls may be `parallel=True`.
- Numba caps the NumPy version. Check its release notes before raising either.
- hatchling 1.32 writes metadata that twine rejects; the pin in `pyproject.toml` is deliberate.
- The tag must equal the version in `pyproject.toml`. PyPI versions cannot be reused.
