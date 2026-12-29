"""The ``edgecem`` command, for people and for scripts.

Every command prints one JSON document on standard output and its progress on standard error.
Exit codes: 0 the result can be used, 1 something broke, 2 the input is wrong, 3 the planner
refuses the problem, 4 the run finished but a check failed, so do not rely on it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

OK, BROKEN, BAD_INPUT, REFUSED, SUSPECT = range(5)
_INTERRUPTED = 130


class _InputError(Exception):
    """The request itself is wrong, as opposed to something breaking while it runs."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit code."""
    args = _parser().parse_args(argv)
    if args.command == "mcp":
        from edgecem.mcp import serve

        serve(args.workspace)
        return OK
    if args.command == "ui":
        from edgecem.ui.server import serve as serve_app

        try:
            with contextlib.suppress(KeyboardInterrupt):  # how a person stops it
                serve_app(args.workspace, args.port, not args.no_browser)
        except (ImportError, OSError) as error:
            _say(f"error: {error}")
            return BROKEN
        return OK
    try:
        code, reply = args.act(args)
    except KeyboardInterrupt:
        _say("cancelled")
        return _INTERRUPTED
    except _InputError as error:
        code, reply = BAD_INPUT, {"status": "failed", "error": str(error)}
        _say(f"error: {error}")
    except ImportError as error:  # an optional package is missing; the message names it
        code, reply = BROKEN, {"status": "failed", "error": str(error)}
        _say(f"error: {error}")
    except Exception as error:  # noqa: BLE001 - reported below with its own exit code
        text = str(error) or type(error).__name__
        traceback.print_exc()
        code, reply = BROKEN, {"status": "failed", "error": text}
        _say(f"error: {text}")
    from edgecem.results import plain

    print(json.dumps(plain(reply), indent=2, allow_nan=False))
    return int(code)


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _read(name: str) -> Any:
    """A problem from a file or from standard input."""
    from edgecem.problem import Problem

    try:
        text = sys.stdin.read() if name == "-" else Path(name).read_text(encoding="utf-8")
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise _InputError(f"{name} is not valid JSON: {error}") from error
    except (OSError, UnicodeDecodeError) as error:
        raise _InputError(f"cannot read {name}: {error}") from error
    if not isinstance(data, dict):
        raise _InputError("a problem is a JSON object; see 'edgecem example'")
    try:
        return Problem.from_dict(data)
    except (ValueError, TypeError) as error:
        raise _InputError(str(error)) from error


def _make_plan(name: str) -> Any:
    from edgecem import planner

    problem = _read(name)
    try:
        work = planner.plan(problem)
    except (ValueError, TypeError, OSError) as error:
        raise _InputError(str(error)) from error
    if not work.feasible:
        reasons = dict.fromkeys(r for c in work.rejected for r in c.objections)
        _say(f"refused: {'; '.join(reasons)}")
    return work


def _example(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.tools import EXAMPLES

    return OK, EXAMPLES[args.antenna]


def _near_field(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.tools import near_field

    try:
        reply = near_field(args.source, args.out, args.replace)
    except (ValueError, OSError) as error:
        raise _InputError(str(error)) from error
    for text in reply.get("warnings", ()):
        _say(f"warning: {text}")
    return (OK if reply["status"] == "ok" else SUSPECT), reply


def _capabilities(_: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.tools import capabilities

    return OK, capabilities()


def _plan(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    work = _make_plan(args.problem)
    return (OK if work.feasible else REFUSED), work.to_dict()


def _run(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem import planner
    from edgecem.bundle import check_fields
    from edgecem.jobs import solver_slot, stop_with_parent
    from edgecem.tools import brief

    work = _make_plan(args.problem)
    if not work.feasible:
        return REFUSED, work.to_dict()
    if args.fields:
        try:
            check_fields(work)
        except ValueError as error:
            raise _InputError(str(error)) from error
    if args.stop_with_parent:
        stop_with_parent()
    with solver_slot(_say):
        outcome = planner.run(work, args.out, progress=_say, fields=args.fields)
    _say(f"wrote {args.out}: {outcome.label}")
    return (OK if outcome.status == "ok" else SUSPECT), brief(outcome.summary)


def _number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _wall(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.problem import LayerSpec
    from edgecem.tolerance import Tolerance
    from edgecem.tools import wall_response

    if bool(args.problem) == bool(args.layer):
        raise _InputError("give either a problem file or one --layer per layer")
    try:
        if args.problem:
            problem = _read(args.problem)
            if problem.radome is None:
                raise ValueError("the problem has no radome")
            layers = problem.radome.layers
            frequencies = args.frequencies_hz or problem.frequencies_hz
        else:
            layers = []
            for text in args.layer:
                thickness, *rest = text.split(",")
                if len(rest) == 1 and not _number(rest[0]):
                    layers.append(LayerSpec(float(thickness), material=rest[0]))
                elif len(rest) in (1, 2):
                    eps_r, loss = float(rest[0]), float(rest[1]) if len(rest) > 1 else None
                    layers.append(LayerSpec(float(thickness), eps_r, loss))
                else:
                    raise ValueError(
                        f"--layer {text!r} is not THICKNESS_M,EPS_R[,LOSS_TANGENT] or "
                        "THICKNESS_M,MATERIAL"
                    )
            frequencies = args.frequencies_hz
            if not frequencies:
                raise ValueError("--layer needs --frequencies-hz")
        tolerance = None
        if args.tolerance:
            limits = [float(x) if x else None for x in args.tolerance.split(",")]
            if len(limits) > 3 or limits[0] is None:
                raise ValueError(
                    "--tolerance is THICKNESS_M[,EPS_R_FRACTION[,LOSS_TANGENT]], for example 5e-5,0.02"
                )
            tolerance = Tolerance(limits[0], *limits[1:])
        reply = wall_response(layers, frequencies, args.incidence_deg, tolerance)
        return SUSPECT if reply.get("status") == "suspect" else OK, reply
    except (ValueError, TypeError, OSError) as error:
        raise _InputError(str(error)) from error


def _render(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.render import render

    try:
        reply = render(
            args.folder,
            args.view,
            args.out,
            theta_deg=args.theta_deg,
            phi_deg=args.phi_deg,
            frequency_hz=args.frequency_hz,
            quantity=args.quantity,
        )
    except (ValueError, OSError) as error:
        raise _InputError(str(error)) from error
    _say(f"wrote {reply['file']}: {reply['label']}")
    return (OK if reply["status"] == "ok" else SUSPECT), reply


def _report(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.report import write_report

    try:
        reply = write_report(args.folder, args.out, explore=not args.no_explore)
    except (ValueError, OSError) as error:
        raise _InputError(str(error)) from error
    _say(f"wrote {reply['file']} ({reply['megabytes']} MB): {reply['label']}")
    return (OK if reply["status"] == "ok" else SUSPECT), reply


def _explore(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    from edgecem.report import write_explore

    try:
        reply = write_explore(args.out)
    except (ValueError, OSError) as error:
        raise _InputError(str(error)) from error
    _say(f"wrote {reply['file']} ({reply['megabytes']} MB); open it in a browser")
    return OK, reply


def _numbers(text: str) -> list[float]:
    try:
        return [float(x) for x in text.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not a comma-separated list") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgecem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"edgecem {version('edgecem')}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, act: Any, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(act=act)
        return sub

    source = "problem file in JSON, or - for standard input; file names in it are relative to here"
    sub = command("example", _example, "print a complete problem to start from")
    sub.add_argument(
        "--antenna",
        default="array",
        choices=("array", "aperture"),
        help="a phased array, or a dish on a gimbal under a nose cone",
    )
    command("capabilities", _capabilities, "list solvers with their measured errors, and limits")
    sub = command("plan", _plan, "choose solvers and estimate cost, without solving")
    sub.add_argument("problem", help=source)
    sub = command("run", _run, "solve a problem, check the result and write a run folder")
    sub.add_argument("problem", help=source)
    sub.add_argument("--out", type=Path, default=Path("edgecem_run"), help="folder for the files")
    sub.add_argument(
        "--fields",
        action="store_true",
        help="also save near fields in every scan plane; this can take longer than the solution",
    )
    sub.add_argument("--stop-with-parent", action="store_true", help=argparse.SUPPRESS)
    sub = command("wall", _wall, "loss and phase of a flat layered wall")
    sub.add_argument("problem", nargs="?", help="take the wall from this problem's radome")
    sub.add_argument(
        "--layer",
        action="append",
        metavar="THICKNESS_M,EPS_R[,LOSS_TANGENT]",
        help="one layer, from the antenna side outward; repeat for more. THICKNESS_M,MATERIAL takes "
        "a material that 'edgecem capabilities' lists, or a .csv file",
    )
    sub.add_argument("--frequencies-hz", type=_numbers, metavar="F1,F2,...")
    sub.add_argument(
        "--incidence-deg",
        type=_numbers,
        metavar="A1,A2,...",
        default=[0.0, 15.0, 30.0, 45.0, 60.0, 75.0],
    )
    sub.add_argument(
        "--tolerance",
        metavar="THICKNESS_M[,EPS_R_FRACTION[,LOSS_TANGENT]]",
        help="also give the extremes of loss and phase when every layer may be off by this much "
        "either way; a limit on eps_r or loss tangent that is left out is the uncertainty stated by the "
        "layer's material",
    )
    sub = command(
        "nearfield", _near_field, "check an antenna's near field, and convert it for a problem"
    )
    sub.add_argument("source", type=Path, help=".csv file, or .and file exported by HFSS")
    sub.add_argument(
        "--out", type=Path, help="write it here as the .csv that near_field.path takes"
    )
    sub.add_argument("--replace", action="store_true", help="let --out replace a file")
    sub = command("render", _render, "draw a run folder as a PNG that carries its label")
    sub.add_argument("folder", type=Path, help="folder written by 'edgecem run'")
    sub.add_argument(
        "--view",
        default="pattern",
        choices=("wave", "magnitude", "pattern", "wall"),
        help="wave and magnitude need a run with --fields",
    )
    sub.add_argument("--out", type=Path, help="PNG file (default: in the run folder)")
    sub.add_argument("--theta-deg", type=float, help="beam (default: the first one scanned)")
    sub.add_argument("--phi-deg", type=float)
    sub.add_argument("--frequency-hz", type=float)
    sub.add_argument(
        "--quantity", default="incidence", choices=("incidence", "loss", "phase"), help="wall only"
    )
    sub = command("report", _report, "write one HTML file that shows a run, offline")
    sub.add_argument("folder", type=Path, help="folder written by 'edgecem run'")
    sub.add_argument("--out", type=Path, help="HTML file (default: report.html in the run folder)")
    sub.add_argument("--no-explore", action="store_true", help="leave out Explore mode")
    sub = command("explore", _explore, "write a page of radomes to play with; nothing is solved")
    sub.add_argument("--out", type=Path, default=Path("explore.html"), help="HTML file")
    sub = command("ui", None, "design, solve and look in a browser, on this computer only")
    sub.add_argument(
        "--workspace", type=Path, default=Path(), help="folder for runs (default: here)"
    )
    sub.add_argument("--port", type=int, default=0, help="default: any that is free")
    sub.add_argument("--no-browser", action="store_true", help="only print the address")
    sub = command("mcp", None, "serve these tools to an agent over standard input and output")
    sub.add_argument("--workspace", help="folder the agent may use (default: as edgecem-mcp)")
    return parser


if __name__ == "__main__":
    sys.exit(main())
