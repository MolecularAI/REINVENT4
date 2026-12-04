"""TCP request handling with a stand-in sampling service."""

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import torch

from reinvent.models.model_factory.sample_batch import SampleBatch, SmilesState
from reinvent.runmodes.samplers.validation import SamplingConfig
from reinvent.servers import tcp
from reinvent.servers.sampling_service import SamplingService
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


_MODEL_FILE = str(Path(__file__).resolve())


class _Service:
    def __init__(self):
        self.calls = []
        self.kwargs = []
        self.model_type = "Libinvent"
        self.config = SamplingConfig(
            parameters={"model_file": _MODEL_FILE, "num_smiles": 1, "unique_molecules": True}
        )
        self.parameters = self.config.parameters

    def sample(self, smiles, num_smiles=None, seed=None, **kwargs):
        self.calls.append((smiles, num_smiles, seed))
        self.kwargs.append(kwargs)
        if smiles == "bad":
            raise ValueError("smiles is required for this model")
        molecules = [{"SMILES": "CCO", "SMILES_state": 1, "NLL": 0.5}]
        return type("Result", (), {"molecules": molecules})()


def _request(address, message, timeout=5):
    with socket.create_connection(address, timeout=timeout) as sock:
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
        assert service.calls == [("CO", 3, None)]

        seeded = _request(address, json.dumps({"smiles": "CO", "num_smiles": 2, "seed": 7}))
        assert seeded[KEY_STATUS] == STATUS_SUCCESS
        assert service.calls[-1] == ("CO", 2, 7)

        invalid_json = _request(address, "{")
        assert invalid_json[KEY_STATUS] == STATUS_ERROR
        assert invalid_json[KEY_ERROR_CODE] == CODE_INVALID_JSON

        invalid_request = _request(address, json.dumps({"smiles": "bad"}))
        assert invalid_request[KEY_STATUS] == STATUS_ERROR
        assert invalid_request[KEY_ERROR_CODE] == CODE_INVALID_REQUEST
        assert "smiles is required" in invalid_request[KEY_ERROR_MESSAGE]

        overridden = _request(
            address,
            json.dumps(
                {
                    "smiles": "CO",
                    "parameters": {"unique_molecules": False, "num_smiles": 4},
                    "filter": {"smarts": ["[#7]"]},
                }
            ),
        )
        assert overridden[KEY_STATUS] == STATUS_SUCCESS
        assert service.calls[-1] == ("CO", 4, None)
        assert service.kwargs[-1]["config"].parameters.unique_molecules is False
        assert service.kwargs[-1]["config"].filter.smarts == ["[#7]"]

        mismatched = _request(address, json.dumps({"sample_strategy": "greedy"}))
        assert mismatched[KEY_STATUS] == STATUS_ERROR
        assert mismatched[KEY_ERROR_CODE] == CODE_INVALID_REQUEST
        assert "sample_strategy" in mismatched[KEY_ERROR_MESSAGE]
    finally:
        _stop(address, thread)


class _FixedSampler:
    """Returns benzene and ethanol on every draw."""

    def __init__(self):
        self.batch_size = 2
        self.sample_strategy = None
        self.randomize_smiles = False
        self.isomeric = False

    def sample(self, smilies):
        return SampleBatch(
            None,
            ["c1ccccc1", "CCO"],
            torch.tensor([1.0, 2.0]),
            ["c1ccccc1", "CCO"],
            np.array([SmilesState.VALID, SmilesState.VALID]),
        )


def _service_with_fixed_sample():
    service = SamplingService.__new__(SamplingService)
    service.model_type = "Reinvent"
    service.config = SamplingConfig(
        parameters={
            "model_file": _MODEL_FILE,
            "num_smiles": 2,
            "unique_molecules": False,
            "randomize_smiles": False,
        }
    )
    service.parameters = service.config.parameters
    service.default_num_smiles = 2
    service.smarts_to_remove = None
    service.sampler = _FixedSampler()
    service._startup_sample_strategy = None
    service._startup_randomize_smiles = False
    service._startup_isomeric = False
    service.allowed_tokens = ({"C", "O", "c"}, set())
    service._lock = threading.Lock()
    return service


def _smiles(response):
    assert response[KEY_STATUS] == STATUS_SUCCESS
    return [molecule["SMILES"] for molecule in response["molecules"]]


def test_smarts_filter_in_a_request_does_not_apply_to_later_requests():
    service = _service_with_fixed_sample()
    errors = []

    def run():
        try:
            _serve(service, "127.0.0.1", 0)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    address = _wait_until_ready(thread, errors)
    try:
        both = {"c1ccccc1", "CCO"}
        assert set(_smiles(_request(address, json.dumps({}), timeout=30))) == both

        filtered = _request(
            address,
            json.dumps({"filter": {"smarts": ["c1ccccc1"]}}),
            timeout=30,
        )
        assert set(_smiles(filtered)) == {"CCO"}

        assert set(_smiles(_request(address, json.dumps({}), timeout=30))) == both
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
