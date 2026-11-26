#!/usr/bin/env python3
"""TCP server for sampling requests against one loaded model.

Start it with:

    python -m reinvent.servers.tcp config.json
"""

import argparse
import socket
import sys
import json
import socketserver
import time
import signal
from typing import Tuple, Any, Dict, Union, Optional
import logging
from datetime import datetime


MY_NAME = "reinvent-server"

KEY_STATUS = "status"
KEY_ERROR_CODE = "error_code"
KEY_ERROR_MESSAGE = "error_message"
KEY_ERROR_DETAILS = "error_details"

STATUS_SUCCESS = "success"
STATUS_ERROR = "error"

CODE_INVALID_JSON = "invalid_json"
CODE_PROCESSING_ERROR = "processing_error"
CODE_SERVER_ERROR = "server_error"
CODE_INVALID_REQUEST = "invalid_request"

# Server startup timeout
SERVER_START_MAX_TIME = 5  # seconds

# Global server instance (for shutdown from signal handlers)
_server_instance = None

logger = logging.getLogger(__name__)


def error_payload(error_code: str, message: str) -> Dict[str, Any]:
    """JSON body for a failed sampling response."""

    return {
        KEY_STATUS: STATUS_ERROR,
        KEY_ERROR_CODE: error_code,
        KEY_ERROR_MESSAGE: message,
        KEY_ERROR_DETAILS: {},
    }


class ServerError(Exception):
    """Exception for server errors with JSON-formatted error message."""
    
    def __init__(self, message: str, error_code: str = CODE_SERVER_ERROR):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.json_error = error_payload(error_code, f"#{MY_NAME}: {message}")


def start(
    config_path: str,
    host: Union[str, Tuple[str, int]] = 'localhost',
    port: int = 0,
) -> Tuple[str, int]:
    """Start server in the main thread (blocks until server stops).
    
    The server loads the sampling model from config_path before accepting requests.
    This function blocks and runs the server until it is stopped.
    
    Parameters
    ----------
    config_path : str
        Path to the sampling config file.
    host : str or Tuple[str, int]
        Hostname (default: 'localhost') or address tuple (host, port)
    port : int
        Port number (default: 0 = find available port).
        Ignored if host is a tuple.

    Returns
    -------
    Tuple[str, int]
        (host, port) where server was running (returns after server stops)
        
    Raises
    ------
    Exception
        If server fails to start
    """
    if isinstance(host, tuple):
        host, port = host[0], host[1]

    from reinvent.servers.sampling_service import SamplingService

    print(f"Loading sampling model from {config_path}", flush=True)
    return _serve(SamplingService(config_path), host, port)


def parse_server(server: Optional[dict] = None) -> Dict[str, Any]:
    """Read the TCP bind address from the ``[server]`` table."""

    server = server or {}
    return {
        "host": server.get("host") or "localhost",
        "port": int(server.get("port") or 0),
    }


def serve(sections: dict, device, host: str = "localhost", port: int = 0) -> Tuple[str, int]:
    """Serve sampling requests on ``host`` and ``port``."""

    from reinvent.servers.sampling_service import SamplingService

    if isinstance(host, tuple):
        host, port = host[0], host[1]

    return _serve(SamplingService(sections=sections, device=device), host, int(port))


def _serve(service, host: str, port: int) -> Tuple[str, int]:
    global _server_instance

    if isinstance(host, tuple):
        host, port = host[0], host[1]

    if port == 0:
        logger.debug("Searching for an available port")
        sock = socket.socket()
        sock.bind((host, 0))
        port = sock.getsockname()[1]
        logger.debug(f"Port {port} is available")
        sock.close()

    print(f"Starting server at {host}:{port}", flush=True)
    print(
        f"Stop it with 'reinvent_server --stop --type tcp --host {host} --port {port}' or press Ctrl+C.",
        flush=True,
    )

    server = socketserver.ThreadingTCPServer((host, port), RequestHandler)
    server.service = service
    print(f"Sampling server ready at {host}:{port}", flush=True)

    _server_instance = server

    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        logger.debug("KeyboardInterrupt received, shutting down server...")
        print("\nShutting down server...")
        server.shutdown()
    finally:
        _server_instance = None
        if hasattr(server, "server_close"):
            server.server_close()
        logger.debug(f"Server stopped at {host}:{port}")

    return host, port


class RequestHandler(socketserver.StreamRequestHandler):
    """Request handler for Reinvent tasks (e.g. molecule generation) requests."""
    
    def handle(self) -> None:
        try:
            # Read message from socket (UTF-8)
            message = self.rfile.read().decode('utf8')
            logger.debug(f"Handling request: {message[:200]}...")  # Log first 200 chars
            
            # Check for shutdown message
            if 'shutdown' in message.lower():
                logger.debug("Shutting down server upon request")
                self.server.shutdown()
                return
            
            if message == '':
                logger.debug("Received empty request")
                return
            
            # Parse JSON request
            try:
                json_msg = json.loads(message)
            except json.decoder.JSONDecodeError as e:
                error_response = error_payload(CODE_INVALID_JSON, f"Invalid JSON: {str(e)}")
                answer = json.dumps(error_response) + '\n'
                self.wfile.write(answer.encode('utf8'))
                return
            
        # Process request using Reinvent
            try:
            # Call the handler function directly (it's in the same module)
                response = _handle_reinvent_request(json_msg, self.server.service)
                logger.debug(f"Response status: {response.get(KEY_STATUS, 'unknown')}")
            except Exception as e:
                logger.error(f"Error processing request: {e}", exc_info=True)
                response = error_payload(CODE_PROCESSING_ERROR, str(e))
            
            # Send response
            answer = json.dumps(response)
            logger.debug(f"Sending response: {answer[:200]}...")  # Log first 200 chars
            answer += '\n'
            self.wfile.write(answer.encode('utf8'))
            
        except Exception as e:
            logger.error(f"Unexpected error in handler: {e}", exc_info=True)
            try:
                error_response = error_payload(
                    CODE_SERVER_ERROR, f"Unexpected server error: {str(e)}"
                )
                answer = json.dumps(error_response) + '\n'
                self.wfile.write(answer.encode('utf8'))
            except Exception:
                pass  # Can't send response if connection is broken
    

def _handle_reinvent_request(request: Dict[str, Any], service) -> Dict[str, Any]:
    """Sample SMILES from the model loaded at server startup.

    Parameters
    ----------
    request : Dict[str, Any]
        JSON object reflecting Reinvent's configuration file, optionally flattened.
    service
        Loaded :class:`SamplingService`.

    Returns
    -------
    Dict[str, Any]
        JSON response with 'status' and the generated molecules.
    """
    print(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}: Handling Reinvent request.")

    started = time.perf_counter()

    from reinvent.servers.sampling_service import parse_sampling_request

    try:
        request = dict(request)
        smiles = request.pop("smiles", None)
        seed = request.pop("seed", None)
        config = parse_sampling_request(service, request)
        molecules = service.sample(
            smiles,
            num_smiles=config.parameters.num_smiles,
            seed=seed,
            config=config,
        ).molecules
    except ValueError as exc:
        return error_payload(CODE_INVALID_REQUEST, str(exc))

    elapsed = time.perf_counter() - started
    logger.info("Sampled %d molecules in %.3f s", len(molecules), elapsed)

    return {
        KEY_STATUS: STATUS_SUCCESS,
        "molecules": molecules,
    }


def main(argv: Optional[list] = None) -> None:
    """Start the sampling server from a config file."""

    from reinvent.utils import setup_logger

    parser = argparse.ArgumentParser(description="REINVENT TCP sampling server")
    parser.add_argument("config", help="Sampling config (JSON, TOML, or YAML)")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)

    setup_logger("reinvent")
    start(args.config, args.host, args.port)


if __name__ == "__main__":
    main()


def add_control_arguments(parser) -> None:
    """Add the TCP address options used by ``reinvent_server --status`` and ``--stop``."""

    parser.add_argument("--host", default="localhost", help="Server address.")
    parser.add_argument("--port", type=int, required=True, help="Server port.")


def _endpoint(target) -> Tuple[str, int]:
    """Accept a ``(host, port)`` tuple or the ``reinvent_server`` arguments."""

    if isinstance(target, tuple):
        host, port = target
    else:
        host = getattr(target, "host", "localhost")
        port = getattr(target, "port", None)
    if port is None:
        raise SystemExit("--port is required")
    return str(host), int(port)


def describe(target) -> str:
    """Address shown for TCP status and stop."""

    host, port = _endpoint(target)
    return f"{host}:{port}"


def stop(target: Union[Tuple[str, int], argparse.Namespace]):
    """Send shutdown request to the server.

    Parameters
    ----------
    target : Tuple[str, int] or argparse.Namespace
        ``(host, port)`` or the ``reinvent_server`` arguments.

    Raises
    ------
    Exception
        If cannot communicate with server
    """
    address = _endpoint(target)
    try:
        socket_connection = socket.create_connection(address, timeout=2.0)
        socket_connection.send('shutdown'.encode('utf8'))
        socket_connection.close()
    except Exception as e:
        raise Exception(f'Could not communicate with socket server at {address}: {e}')


def status(target: Union[Tuple[str, int], argparse.Namespace]) -> Dict[str, Any]:
    """Check server status by attempting to connect.

    Parameters
    ----------
    target : Tuple[str, int] or argparse.Namespace
        ``(host, port)`` or the ``reinvent_server`` arguments.

    Returns
    -------
    Dict[str, Any]
        Dictionary with status information:
        - 'running': bool, whether server is responding
        - 'host': str, hostname
        - 'port': int, port number
        - 'location': str, address shown to the user
        - 'error': str or None, error message if connection failed

    Note
    ----
    This function does not send a request, it only checks if the server
    is accepting connections.
    """
    host, port = _endpoint(target)
    location = f"{host}:{port}"
    try:
        sock = socket.create_connection((host, port), timeout=2.0)
        sock.close()
        return {
            'running': True,
            'host': host,
            'port': port,
            'location': location,
            'error': None
        }
    except Exception as e:
        return {
            'running': False,
            'host': host,
            'port': port,
            'location': location,
            'error': str(e)
        }

