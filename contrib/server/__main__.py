"""Start, stop, or query the contributed REINVENT TCP server.

Run from the repository root:

    python -m contrib.server --server-start --host localhost --port 5000
"""

import argparse
import logging
import sys

from .server import start, status, stop


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TCP server for REINVENT4")
    group = parser.add_argument_group("server")
    group.add_argument("--server-start", action="store_true", help="Run the server")
    group.add_argument("--server-stop", action="store_true", help="Stop a running server")
    group.add_argument("--server-status", action="store_true", help="Check whether a server accepts connections")
    group.add_argument("--host", default="localhost", help="Server hostname")
    group.add_argument("--port", type=int, help="Server port (0 selects a free port when starting)")
    args = parser.parse_args()

    chosen = [args.server_start, args.server_stop, args.server_status]
    if sum(chosen) != 1:
        parser.error("Specify one of --server-start, --server-stop, or --server-status")
    if (args.server_stop or args.server_status) and args.port is None:
        parser.error("--port is required for --server-stop and --server-status")
    if args.server_start and args.port is None:
        args.port = 0
    return args


def main() -> int:
    args = parse_arguments()
    address = (args.host, args.port)

    if args.server_start:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        start(address)
        return 0
    if args.server_stop:
        stop(address)
        return 0

    info = status(address)
    print("RUNNING" if info["running"] else "NOT RUNNING")
    return 0 if info["running"] else 1


if __name__ == "__main__":
    sys.exit(main())
