"""TCP request handling with a stand-in sampling service."""

import json
import socket
import threading
import time

from reinvent.servers import tcp
from reinvent.servers.tcp import (
    CODE_INVALID_JSON,
    CODE_INVALID_REQUEST,
    KEY_ERROR_CODE,
    KEY_ERROR_MESSAGE,
    KEY_STATUS,
    STATUS_ERROR,
    STATUS_SUCCESS,
    _serve,
    status,
    stop,
)


class _Service:
    def __init__(self):
        self.calls = []

    def sample(self, smiles, num_smiles=None):
        self.calls.append((smiles, num_smiles))
        if smiles == "bad":
            raise ValueError("smiles is required for this model")
        return [{"SMILES": "CCO", "SMILES_state": 1, "NLL": 0.5}]


def _request(address, message):
    with socket.create_connection(address, timeout=5) as sock:
        sock.sendall(message.encode("utf8"))
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    return json.loads(b"".join(chunks))


def _wait_until_ready(thread, errors, timeout=5):
    deadline = time.time() + timeout
    while tcp._server_instance is None:
        if errors:
            raise errors[0]
        if not thread.is_alive():
            raise RuntimeError("TCP server stopped before it was ready")
        if time.time() > deadline:
            raise TimeoutError("TCP server did not become ready")
        time.sleep(0.02)
    return tcp._server_instance.server_address


def _start():
    service = _Service()
    errors = []

    def run():
        try:
            _serve(service, "127.0.0.1", 0)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    address = _wait_until_ready(thread, errors)
    return service, address, thread


def _stop(address, thread):
    if thread.is_alive():
        try:
            stop(address)
        except Exception:
            if tcp._server_instance is not None:
                tcp._server_instance.shutdown()
        thread.join(timeout=5)


def test_tcp_server_samples_and_reports_request_errors():
    service, address, thread = _start()
    try:
        assert status(address)["running"] is True

        sampled = _request(address, json.dumps({"smiles": "CO", "num_smiles": 3}))
        assert sampled == {
            KEY_STATUS: STATUS_SUCCESS,
            "molecules": [{"SMILES": "CCO", "SMILES_state": 1, "NLL": 0.5}],
        }
        assert service.calls == [("CO", 3)]

        invalid_json = _request(address, "{")
        assert invalid_json[KEY_STATUS] == STATUS_ERROR
        assert invalid_json[KEY_ERROR_CODE] == CODE_INVALID_JSON

        invalid_request = _request(address, json.dumps({"smiles": "bad"}))
        assert invalid_request[KEY_STATUS] == STATUS_ERROR
        assert invalid_request[KEY_ERROR_CODE] == CODE_INVALID_REQUEST
        assert "smiles is required" in invalid_request[KEY_ERROR_MESSAGE]
    finally:
        _stop(address, thread)


def test_tcp_stop_makes_status_report_the_server_gone():
    _, address, thread = _start()
    try:
        assert status(address)["running"] is True
        stop(address)
        thread.join(timeout=5)
        assert thread.is_alive() is False
        assert status(address)["running"] is False
    finally:
        _stop(address, thread)
