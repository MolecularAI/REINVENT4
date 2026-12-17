"""Unit tests for the REINVENT TCP server."""

import json
import logging
import socket
import sys
import threading
import time

import pytest

from contrib.server import server
from contrib.server.__main__ import parse_arguments


def test_with_output_file_sets_null_when_absent():
    request = {
        "run_type": "sampling",
        "parameters": {"num_smiles": 2, "model_file": "model.prior"},
    }

    configuration = server._with_output_file(request)

    assert configuration["parameters"]["output_file"] is None
    assert "output_file" not in request["parameters"]


def test_with_output_file_ignores_a_top_level_output_file():
    request = {
        "run_type": "sampling",
        "output_file": "ignored.csv",
        "parameters": {"num_smiles": 2},
    }

    configuration = server._with_output_file(request)

    assert configuration["parameters"]["output_file"] is None
    assert configuration["output_file"] == "ignored.csv"
    assert "output_file" not in request["parameters"]


def test_with_output_file_keeps_a_configured_path():
    request = {
        "run_type": "sampling",
        "parameters": {"output_file": "kept.csv", "num_smiles": 4},
    }

    configuration = server._with_output_file(request)

    assert configuration["parameters"]["output_file"] == "kept.csv"


def test_with_output_file_keeps_an_explicit_null():
    request = {"run_type": "sampling", "parameters": {"output_file": None}}

    configuration = server._with_output_file(request)

    assert configuration["parameters"]["output_file"] is None


def test_with_output_file_leaves_other_run_types_unchanged():
    request = {
        "run_type": "scoring",
        "parameters": {"smiles_file": "molecules.smi"},
    }

    configuration = server._with_output_file(request)

    assert "output_file" not in configuration["parameters"]
    assert configuration["parameters"] == request["parameters"]


def test_start_with_port_zero_binds_once(caplog):
    caplog.set_level(logging.INFO)
    thread = threading.Thread(
        target=server.start, args=(("localhost", 0),), daemon=True
    )
    thread.start()
    deadline = time.time() + 5
    address = None
    while time.time() < deadline:
        for record in caplog.records:
            if record.message.startswith("REINVENT server listening on "):
                address = record.args
                break
        if address is not None and server.status(address)["running"]:
            break
        time.sleep(0.05)
    if address is None:
        raise RuntimeError("server did not start")

    try:
        host, port = address
        assert port != 0
        assert server.status((host, port))["running"] is True
    finally:
        if server.status(address)["running"]:
            server.stop(address)
        thread.join(timeout=5)


def test_status_reports_a_closed_port():
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]

    info = server.status(("localhost", port))

    assert info["running"] is False
    assert info["port"] == port
    assert info["error"]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def _send(address: tuple[str, int], payload: bytes) -> str:
    with socket.create_connection(address, timeout=5) as connection:
        connection.sendall(payload)
        connection.shutdown(socket.SHUT_WR)
        return connection.recv(1_000_000).decode("utf-8")


@pytest.fixture
def running_server():
    port = _free_port()
    address = ("localhost", port)
    thread = threading.Thread(target=server.start, args=(address,), daemon=True)
    thread.start()
    deadline = time.time() + 5
    while time.time() < deadline and not server.status(address)["running"]:
        time.sleep(0.05)
    if not server.status(address)["running"]:
        raise RuntimeError("server did not start")
    yield address
    if server.status(address)["running"]:
        server.stop(address)
    thread.join(timeout=5)


def test_handler_returns_molecules(monkeypatch, running_server):
    monkeypatch.setattr(
        server,
        "run_request",
        lambda request: [{"SMILES": "CCO", "NLL": 1.25}],
    )

    response = json.loads(_send(running_server, b'{"parameters": {"num_smiles": 1}}'))

    assert response == {
        "status": "SUCCESS",
        "molecules": [{"SMILES": "CCO", "NLL": 1.25}],
    }


def test_handler_omits_molecules_when_the_run_returns_none(monkeypatch, running_server):
    monkeypatch.setattr(server, "run_request", lambda request: None)

    response = json.loads(_send(running_server, b'{"run_type": "staged_learning"}'))

    assert response == {"status": "SUCCESS"}


def test_handler_rejects_invalid_json(running_server):
    response = json.loads(_send(running_server, b"{"))

    assert response["status"] == "ERROR"
    assert response["error_code"] == "INVALID_JSON"


def test_handler_reports_processing_errors(monkeypatch, running_server):
    def fail(request):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(server, "run_request", fail)

    response = json.loads(_send(running_server, b'{"parameters": {}}'))

    assert response["status"] == "ERROR"
    assert response["error_code"] == "PROCESSING_ERROR"
    assert response["error_message"] == "sampling failed"
    assert "original_request" not in response


def test_handler_ignores_an_empty_request(running_server):
    assert _send(running_server, b"   ") == ""


def test_stop_makes_status_report_not_running(running_server):
    server.stop(running_server)
    deadline = time.time() + 5
    while time.time() < deadline and server.status(running_server)["running"]:
        time.sleep(0.05)

    assert server.status(running_server)["running"] is False


def test_parse_arguments_requires_one_operation(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["contrib.server"])

    with pytest.raises(SystemExit):
        parse_arguments()


def test_parse_arguments_start_defaults_port_to_zero(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["contrib.server", "--server-start"])

    args = parse_arguments()

    assert args.server_start is True
    assert args.port == 0
