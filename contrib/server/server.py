"""Light TCP server for one REINVENT run per request.

Contributed code in ``contrib/server``, outside the installed ``reinvent``
package.

The request JSON is passed to ``reinvent.Reinvent.main`` on stdin. The
response is written only after that call returns, so the connection stays
open for the whole run. A long lasting job can outlast a
client socket timeout. For ``run_type`` ``sampling``, ``parameters.output_file``
is set to ``None`` when the request does not already define ``output_file``.
Other run types are forwarded unchanged. ``config_format`` is ``"json"`` on
the arguments object, because stdin has no file extension.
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


def start(address: tuple[str, int] = ("localhost", 0)) -> tuple[str, int]:
    """Run the server until it is stopped.

    :param address: ``(host, port)`` to bind; port ``0`` selects a free port
    :returns: the address the server was bound to
    """

    server = socketserver.ThreadingTCPServer(address, RequestHandler)
    host, port = server.server_address
    logger.info("REINVENT server listening on %s:%s", host, port)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        server.shutdown()
    finally:
        server.server_close()
    return host, port


def stop(address: tuple[str, int]) -> None:
    """Ask a running server to shut down.

    Returns once the shutdown message has been sent, which can be before the
    server has closed its socket. Callers that need the port free should poll
    ``status`` until ``running`` is false.
    """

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
                }
            )
            return

        response = {"status": "SUCCESS"}
        if results is not None:
            response["molecules"] = results
        self._write(response)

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

    parameters = configuration.get("parameters")
    if parameters is None:
        parameters = {}
        configuration["parameters"] = parameters
    if isinstance(parameters, dict) and "output_file" not in parameters:
        parameters["output_file"] = None
    return configuration
