"""One sampling request against a TCP server loaded from the test configuration."""

import json
import socket
import threading
import time

import pytest

from reinvent.runmodes.utils.helpers import set_torch_device
from reinvent.servers import tcp
from reinvent.servers.tcp import (
    CODE_INVALID_REQUEST,
    KEY_ERROR_CODE,
    KEY_STATUS,
    STATUS_ERROR,
    STATUS_SUCCESS,
    serve,
    status,
    stop,
)


def _request(address, payload):
    with socket.create_connection(address, timeout=30) as sock:
        sock.sendall(json.dumps(payload).encode("utf8"))
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return json.loads(b"".join(chunks))


def _wait_until_ready(thread, errors, timeout=180):
    deadline = time.time() + timeout
    while tcp._server_instance is None:
        if errors:
            raise errors[0]
        if not thread.is_alive():
            raise RuntimeError("sampling server stopped before it was ready")
        if time.time() > deadline:
            raise TimeoutError("sampling server did not become ready")
        time.sleep(0.1)
    return tcp._server_instance.server_address


@pytest.mark.integration
def test_tcp_server_samples_reinvent(json_config, pytestconfig):
    """Reinvent samples without an input SMILES file. The request sets the sample size."""

    device = pytestconfig.getoption("device")
    set_torch_device(device)
    num_smiles = 2
    sections = {
        "parameters": {
            "model_file": json_config["PRIOR_PATH"],
            "num_smiles": 8,
            "unique_molecules": False,
            "randomize_smiles": False,
        }
    }
    errors = []

    def run():
        try:
            serve(sections, device, "127.0.0.1", 0)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        address = _wait_until_ready(thread, errors)
        assert status(address)["running"] is True

        response = _request(address, {"num_smiles": num_smiles})
        assert response[KEY_STATUS] == STATUS_SUCCESS
        molecules = response["molecules"]
        assert len(molecules) == num_smiles
        for record in molecules:
            assert set(record) == {"SMILES", "SMILES_state", "NLL"}
            assert isinstance(record["SMILES"], str) and record["SMILES"]
            assert isinstance(record["NLL"], (int, float))

        def smiles_for(seed):
            response = _request(address, {"num_smiles": num_smiles, "seed": seed})
            assert response[KEY_STATUS] == STATUS_SUCCESS
            return [record["SMILES"] for record in response["molecules"]]

        assert smiles_for(7) == smiles_for(7)
        assert smiles_for(7) != smiles_for(8)

        rejected = _request(address, {"num_smiles": num_smiles, "seed": -1})
        assert rejected[KEY_STATUS] == STATUS_ERROR
        assert rejected[KEY_ERROR_CODE] == CODE_INVALID_REQUEST

        stop(address)
        thread.join(timeout=30)
        assert thread.is_alive() is False
        assert status(address)["running"] is False
    finally:
        if thread.is_alive():
            try:
                stop(tcp._server_instance.server_address)
            except Exception:
                if tcp._server_instance is not None:
                    tcp._server_instance.shutdown()
            thread.join(timeout=30)
