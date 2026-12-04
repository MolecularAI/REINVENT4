"""Shared sampling analysis, without loading a model."""

from types import SimpleNamespace

import numpy as np
import torch

from reinvent.models.model_factory.sample_batch import SampleBatch, SmilesState
from reinvent.runmodes.samplers import run_sampling as sampling


def test_mol2mol_target_likelihood_is_returned_for_the_caller_to_write(monkeypatch, tmp_path):
    batch = SampleBatch(
        ["C"],
        ["CO"],
        torch.tensor([1.5]),
        ["CO"],
        np.array([SmilesState.VALID]),
    )
    monkeypatch.setattr(sampling, "draw_sample", lambda *args: batch)
    monkeypatch.setattr(sampling, "mol2mol_indices", lambda sampled: (None, [0]))
    monkeypatch.setattr(sampling, "mol2mol_tanimoto", lambda *args: [0.2])

    class Sampler:
        def check_nll(self, inputs, targets):
            assert inputs == ["C"]
            assert targets == ["CC"]
            return ["C"], ["CC"], [0.4], [2.5]

    result = sampling.sample_molecules(
        Sampler(),
        "Mol2Mol",
        ["C"],
        filter_duplicate_and_invalid=False,
        smarts_to_remove=None,
        target_smilies=["CC"],
    )

    assert result.target_nll == (
        list(sampling.HEADERS["Mol2Mol"]),
        [("C", "CC", 0.4, 2.5)],
    )
    assert list(tmp_path.iterdir()) == []


def test_target_likelihood_is_skipped_without_target_smiles(monkeypatch):
    batch = SampleBatch(
        None,
        ["C"],
        torch.tensor([1.0]),
        ["C"],
        np.array([SmilesState.VALID]),
    )
    monkeypatch.setattr(sampling, "draw_sample", lambda *args: batch)

    class Sampler:
        def check_nll(self, inputs, targets):
            raise AssertionError("check_nll should not run")

    result = sampling.sample_molecules(
        Sampler(),
        "Reinvent",
        None,
        filter_duplicate_and_invalid=False,
        smarts_to_remove=None,
    )

    assert result.target_nll is None
    assert [molecule["SMILES"] for molecule in result.molecules] == ["C"]


def test_run_sampling_creates_uses_and_closes_a_service(monkeypatch, tmp_path):
    from reinvent.servers import sampling_service as service_mod

    output = tmp_path / "out.csv"
    seen = {}

    class FakeService:
        def __init__(self, config_path=None, *, sections=None, device=None):
            seen["sections"] = sections
            seen["device"] = device
            self.parameters = SimpleNamespace(
                output_file=str(output),
                smiles_file=None,
                num_smiles=2,
                model_file="model.prior",
                target_smiles_path="",
                target_nll_file=str(tmp_path / "nll.csv"),
            )
            self.config = SimpleNamespace(model_dump=lambda: {"ok": True})
            self.model_type = "Reinvent"
            self.allowed_tokens = ({"C"}, set())

        def sample(self, smiles, num_smiles=None, seed=None, *, reporters=None, target_smilies=None):
            seen["sample"] = (smiles, num_smiles, seed, target_smilies)
            return sampling.SampleResult(
                ["SMILES", "SMILES_state", "NLL"],
                [{"SMILES": "C", "SMILES_state": 1, "NLL": 0.2}],
            )

        def close(self):
            seen["closed"] = True

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

    monkeypatch.setattr(service_mod, "SamplingService", FakeService)
    written = {}

    def write_config(config):
        written["config"] = config

    sampling.run_sampling(
        {"parameters": {"model_file": "model.prior"}},
        "cpu",
        None,
        write_config=write_config,
    )

    assert seen["device"] == "cpu"
    assert seen["sections"]["parameters"]["model_file"] == "model.prior"
    assert seen["sample"] == (None, None, None, None)
    assert seen["closed"] is True
    assert written == {"config": {"ok": True}}
    assert output.read_text().splitlines() == ["SMILES,SMILES_state,NLL", "C,1,0.2"]
