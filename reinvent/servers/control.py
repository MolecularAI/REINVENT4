"""Start, status, and stop for a REINVENT server."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


def _add_common(parser, required: bool):
    action = parser.add_mutually_exclusive_group(required=required)
    action.add_argument(
        "--start",
        metavar="FILE",
        type=lambda name: Path(name).resolve(),
        help="Sampling server config. Same run as reinvent FILE when run_type is server.",
    )
    action.add_argument(
        "--status",
        action="store_true",
        help="Report whether the server is accepting connections.",
    )
    action.add_argument(
        "--stop",
        action="store_true",
        help="Ask the server to stop.",
    )
    parser.add_argument(
        "--type",
        default="tcp",
        help=(
            "Server module in reinvent.servers. "
            "With --status and --stop, that module adds its own options."
        ),
    )
    return parser


def _parse(argv=None):
    # Help is added on the second parser, after the selected server has added
    # the options it uses for status and stop.
    known, _ = _add_common(argparse.ArgumentParser(add_help=False), required=False).parse_known_args(argv)
    parser = _add_common(
        argparse.ArgumentParser(
            description="Start, query, or stop a REINVENT server",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        ),
        required=True,
    )
    if known.status or known.stop:
        add_arguments = getattr(_server(known.type), "add_control_arguments", None)
        if add_arguments is None:
            parser.error(
                f"Server type {known.type!r} does not support --status or --stop"
            )
        add_arguments(parser)
    return parser.parse_args(argv)


def _server(kind: str):
    try:
        return importlib.import_module(f"reinvent.servers.{kind}")
    except ModuleNotFoundError as exc:
        raise SystemExit(f"Unknown server type {kind!r}") from exc


def _start(config_path: Path):
    """Start a server the same way ``reinvent config`` does."""

    from reinvent.Reinvent import main

    main(
        argparse.Namespace(
            config_filename=config_path,
            config_format="toml",
            device=None,
            log_filename=None,
            log_level="info",
            seed=None,
            dotenv_filename=None,
            enable_rdkit_log_levels=None,
        )
    )


def _location(module, args, result=None) -> str:
    if result and result.get("location"):
        return result["location"]
    describe = getattr(module, "describe", None)
    if describe is not None:
        return describe(args)
    return args.type


def _status(args):
    module = _server(args.type)
    result = module.status(args)
    location = _location(module, args, result)
    if result["running"]:
        print(f"{args.type} server accepting connections at {location}")
        return

    print(
        f"{args.type} server is not accepting connections at {location}: {result['error']}",
        file=sys.stderr,
    )
    sys.exit(1)


def _stop(args):
    module = _server(args.type)
    module.stop(args)
    print(f"Stop request sent to {args.type} server at {_location(module, args)}")


def main_script(argv=None):
    args = _parse(argv)
    if args.start:
        _start(args.start)
    elif args.status:
        _status(args)
    else:
        _stop(args)
