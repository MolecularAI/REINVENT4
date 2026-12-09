"""Integration test for the REINVENT TCP server."""

import json
import os
import socket
import threading
import time

import pytest

from reinvent.server import server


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


@pytest.mark.integration
def test_server_returns_sampled_molecules(json_config, pytestconfig, tmp_path, running_server):
    """A sampling request is run once and its rows are returned without a CSV file."""

    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        request = {
            "run_type": "sampling",
            "device": pytestconfig.getoption("device"),
            "parameters": {
                "model_file": json_config["PRIOR_PATH"],
                "num_smiles": 2,
                "unique_molecules": False,
                "randomize_smiles": False,
            },
        }
        response = json.loads(_send(running_server, json.dumps(request).encode("utf-8")))
    finally:
        os.chdir(previous)

    assert response["status"] == "SUCCESS"
    molecules = response["molecules"]
    assert len(molecules) == 2
    for molecule in molecules:
        assert set(molecule) == {"SMILES", "SMILES_state", "NLL"}
        assert molecule["SMILES"]
    assert not (tmp_path / "samples.csv").exists()
