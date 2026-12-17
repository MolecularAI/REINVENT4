"""Integration test for the REINVENT TCP server."""

import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from contrib.server import server

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXAMPLE_REQUEST = _REPO_ROOT / "contrib" / "server" / "example_request.json"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]


def _send(address: tuple[str, int], payload: bytes) -> str:
    with socket.create_connection(address, timeout=180) as connection:
        connection.sendall(payload)
        connection.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = connection.recv(1_000_000)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")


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


def _example_request(device: str) -> dict:
    """Load the contributed sampling request and resolve its model path."""

    with _EXAMPLE_REQUEST.open() as handle:
        request = json.load(handle)
    model_file = Path(request["parameters"]["model_file"])
    if not model_file.is_absolute():
        model_file = _REPO_ROOT / model_file
    if not model_file.is_file():
        pytest.skip(f"model file not found: {model_file}")
    request["parameters"]["model_file"] = str(model_file)
    request["device"] = device
    return request


@pytest.mark.integration
def test_server_returns_sampled_molecules(pytestconfig, tmp_path, running_server):
    """A sampling request is run once and its rows are returned without a CSV file."""

    request = _example_request(pytestconfig.getoption("device"))
    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        response = json.loads(_send(running_server, json.dumps(request).encode("utf-8")))
    finally:
        os.chdir(previous)

    assert response["status"] == "SUCCESS"
    molecules = response["molecules"]
    assert len(molecules) == request["parameters"]["num_smiles"]
    for molecule in molecules:
        assert set(molecule) == {"SMILES", "SMILES_state", "NLL"}
        assert molecule["SMILES"]
    assert not (tmp_path / "samples.csv").exists()
