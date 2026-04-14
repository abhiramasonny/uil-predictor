import argparse
import sys

from .backvalidate import main as backvalidate_main
from .collect import main as collect_main
from .merge import main as merge_main
from .predict import main as predict_main
from .predict_any import main as predict_any_main
from .serve_dashboard import main as serve_main
from .tune import main as tune_main


COMMANDS = {
    "collect": collect_main,
    "merge": merge_main,
    "predict": predict_main,
    "predict-any": predict_any_main,
    "backvalidate": backvalidate_main,
    "tune": tune_main,
    "serve": serve_main,
}


def top_level_parser():
    parser = argparse.ArgumentParser(
        description="UIL toolbox: collect, merge, predict, predict-any, backvalidate, tune, and serve",
    )
    parser.add_argument(
        "command",
        choices=sorted(COMMANDS.keys()),
        help="Command to run",
    )
    return parser


def main():
    argv = sys.argv[1:]

    if not argv or argv[0] in {"-h", "--help"}:
        top_level_parser().print_help()
        return

    command_name = argv[0]
    command = COMMANDS.get(command_name)
    if command is None:
        top_level_parser().error(
            f"invalid command: {command_name!r} (choose from {', '.join(sorted(COMMANDS))})"
        )
        return

    sys.argv = [f"uil_tools {command_name}", *argv[1:]]
    command()
