"""Light TCP server for one REINVENT run per request.

Contributed code in ``contrib/server``, outside the installed ``reinvent``
package.

The request JSON is passed to ``reinvent.Reinvent.main`` on stdin. For
``run_type`` ``sampling``, ``parameters.output_file`` is set to ``None`` when
the request does not already define ``output_file``. Other run types are
forwarded unchanged. ``config_format`` is ``"json"`` on the arguments object,
because stdin has no file extension.
"""

from __future__ import annotations

import copy
import io
import json
import logging
import socket
import socketserver
import sys
import threading
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

_reinvent_lock = threading.Lock()
_server_instance = None


def start(host: str | tuple[str, int] = "localhost", port: int = 0) -> tuple[str, int]:
    """Run the server until it is stopped.

    :param host: hostname, or an ``(host, port)`` address
    :param port: port number; ``0`` selects a free port. Ignored when ``host`` is an address
    :returns: the address the server was bound to
    """

    global _server_instance

    if isinstance(host, tuple):
        host, port = host

    if port == 0:
        with socket.socket() as sock:
            sock.bind((host, 0))
            port = sock.getsockname()[1]

    server = socketserver.ThreadingTCPServer((host, port), RequestHandler)
    _server_instance = server
    logger.info("REINVENT server listening on %s:%s", host, port)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        server.shutdown()
    finally:
        _server_instance = None
        server.server_close()
    return host, port


def stop(address: tuple[str, int]) -> None:
    """Ask a running server to shut down."""

    with socket.create_connection(address, timeout=2.0) as connection:
        connection.sendall(b"shutdown")


def status(address: tuple[str, int]) -> dict[str, Any]:
    """Report whether ``address`` accepts connections."""

    host, port = address
    try:
        with socket.create_connection(address, timeout=2.0):
            pass
        return {"running": True, "host": host, "port": port, "error": None}
    except OSError as exc:
        return {"running": False, "host": host, "port": port, "error": str(exc)}


class RequestHandler(socketserver.StreamRequestHandler):
    """Read one JSON request and write one JSON response."""

    def handle(self) -> None:
        message = self.rfile.read().decode("utf-8")
        if message.strip().lower() == "shutdown":
            self.server.shutdown()
            return
        if not message.strip():
            return

        try:
            request = json.loads(message)
        except json.JSONDecodeError as exc:
            self._write({"status": "ERROR", "error_code": "INVALID_JSON", "error_message": str(exc)})
            return

        try:
            results = run_request(request)
        except Exception as exc:
            logger.exception("Request failed")
            self._write(
                {
                    "status": "ERROR",
                    "error_code": "PROCESSING_ERROR",
                    "error_message": str(exc),
                    "original_request": request,
                }
            )
            return

        self._write({"status": "SUCCESS", "molecules": results})

    def _write(self, payload: dict) -> None:
        self.wfile.write(json.dumps(payload).encode("utf-8") + b"\n")


def run_request(request: dict) -> Any:
    """Run ``request`` through ``Reinvent.main`` and return its result."""

    from reinvent.Reinvent import main as reinvent_main

    configuration = _with_output_file(request)
    args = SimpleNamespace(
        config_filename=None,
        config_format="json",
        device=None,
        seed=None,
        log_level="warning",
        log_filename=None,
        dotenv_filename=None,
        enable_rdkit_log_levels=None,
    )
    previous_stdin = sys.stdin
    try:
        with _reinvent_lock:
            sys.stdin = io.StringIO(json.dumps(configuration))
            try:
                return reinvent_main(args)
            finally:
                sys.stdin = previous_stdin
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        raise RuntimeError(f"reinvent exited with status {code}") from exc


def _with_output_file(request: dict) -> dict:
    """Copy ``request`` and, for sampling, set ``parameters.output_file`` when it is absent."""

    configuration = copy.deepcopy(request)
    if configuration.get("run_type") != "sampling":
        return configuration
    if "output_file" in configuration:
        return configuration

    parameters = configuration.get("parameters")
    if parameters is None:
        parameters = {}
        configuration["parameters"] = parameters
    if isinstance(parameters, dict) and "output_file" not in parameters:
        parameters["output_file"] = None
    return configuration
