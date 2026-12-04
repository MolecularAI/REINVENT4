"""Input checks for a sampling server, without loading a model."""

import threading
from pathlib import Path

import pytest
import torch

from reinvent.runmodes.samplers.run_sampling import MODELS_NEEDING_INPUT, SampleResult
from reinvent.runmodes.samplers.validation import SamplingConfig
from reinvent.servers.sampling_service import (
    SamplingService,
    _apply_stereochemistry_from_metadata,
    _non_negative_int,
    _positive_int,
    _with_default_num_smiles,
    parse_sampling_request,
)


def _bare(model_type, tokens=None):
    service = SamplingService.__new__(SamplingService)
    service.model_type = model_type
    service.allowed_tokens = tokens if tokens is not None else ({"C", "O"}, set())
    return service


def test_missing_config_is_rejected():
    with pytest.raises(ValueError, match="sampling config is required"):
        SamplingService()


def test_reinvent_ignores_input_smiles():
    service = _bare("Reinvent")
    assert service._input_smilies(None) is None
    assert service._input_smilies("CO") is None


@pytest.mark.parametrize("model_type", sorted(MODELS_NEEDING_INPUT))
def test_models_that_need_input_require_smiles(model_type):
    service = _bare(model_type)
    with pytest.raises(ValueError, match="smiles is required"):
        service._input_smilies(None)
    with pytest.raises(ValueError, match="smiles is required"):
        service._input_smilies("")
    with pytest.raises(ValueError, match="smiles is required"):
        service._input_smilies("   ")


def test_input_smiles_must_be_text():
    service = _bare("Libinvent")
    with pytest.raises(ValueError, match="SMILES string or a list"):
        service._input_smilies(1)
    with pytest.raises(ValueError, match="SMILES string or a list"):
        service._input_smilies(["CO", 1])


def test_input_smiles_are_checked_against_the_vocabulary():
    service = _bare("Mol2Mol")
    assert service._input_smilies("CO") == ["CO"]
    assert service._input_smilies(["C", "O"]) == ["C", "O"]
    with pytest.raises(ValueError, match="not supported"):
        service._input_smilies("N")


@pytest.mark.parametrize(
    "value",
    [True, False, 0, -1, 1.5, "2"],
)
def test_num_smiles_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="positive integer"):
        _positive_int(value, 10)


def test_omitted_num_smiles_defaults_to_two():
    original = {"parameters": {"model_file": "prior.model"}}
    sections = _with_default_num_smiles(original)
    assert sections["parameters"]["num_smiles"] == 1
    assert "num_smiles" not in original["parameters"]


def test_explicit_num_smiles_is_kept():
    sections = _with_default_num_smiles({"parameters": {"model_file": "prior.model", "num_smiles": 8}})
    assert sections["parameters"]["num_smiles"] == 8


def test_num_smiles_defaults_when_omitted():
    assert _positive_int(None, 10) == 10
    assert _positive_int(4, 10) == 4


@pytest.mark.parametrize("value", [True, False, -1, 1.5, "2"])
def test_seed_must_be_a_non_negative_integer(value):
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        _non_negative_int(value, "seed")


def test_omitted_seed_stays_unset():
    assert _non_negative_int(None, "seed") is None
    assert _non_negative_int(0, "seed") == 0


def test_omitted_seed_leaves_the_generators_unchanged(monkeypatch):
    from reinvent.servers import sampling_service as mod

    service = SamplingService.__new__(SamplingService)
    service.model_type = "Reinvent"
    service.default_num_smiles = 1
    service.sampler = type("Sampler", (), {"batch_size": 1, "sample_strategy": "multinomial"})()
    service.parameters = type("P", (), {"unique_molecules": False})()
    service.smarts_to_remove = None
    service._lock = threading.Lock()
    calls = []

    monkeypatch.setattr(mod, "set_seed", calls.append)
    monkeypatch.setattr(mod, "sample_molecules", lambda **kwargs: SampleResult([], []))

    service.sample(None, 1)

    assert calls == []


def test_seed_is_reset_before_the_sample(monkeypatch):
    from reinvent.servers import sampling_service as mod

    draws = []

    class Sampler:
        batch_size = 1
        sample_strategy = "multinomial"

        def sample(self, smilies):
            draws.append(int(torch.randint(0, 1_000_000, (1,))))

    service = SamplingService.__new__(SamplingService)
    service.model_type = "Reinvent"
    service.default_num_smiles = 1
    service.sampler = Sampler()
    service.parameters = type("P", (), {"unique_molecules": False})()
    service.smarts_to_remove = None
    service._lock = threading.Lock()

    def _sample(sampler, *args, **kwargs):
        sampler.sample(None)
        return type("Result", (), {"molecules": []})()

    monkeypatch.setattr(mod, "sample_molecules", _sample)

    service.sample(None, 1, seed=1)
    service.sample(None, 1, seed=2)
    service.sample(None, 1, seed=1)

    assert draws[0] == draws[2]
    assert draws[0] != draws[1]


_MODEL_FILE = str(Path(__file__).resolve())


def _configured(model_type, **parameter_overrides):
    parameters = {"model_file": _MODEL_FILE, "num_smiles": 5, "unique_molecules": True}
    parameters.update(parameter_overrides)
    service = SamplingService.__new__(SamplingService)
    service.model_type = model_type
    service.config = SamplingConfig(parameters=parameters, filter={"smarts": ["[#6]"]})
    service.parameters = service.config.parameters
    service.default_num_smiles = service.parameters.num_smiles
    service.smarts_to_remove = list(service.config.filter.smarts)
    service.allowed_tokens = ({"C", "O"}, set())
    return service


def test_omitted_request_fields_keep_the_startup_configuration():
    service = _configured("Reinvent")
    config = parse_sampling_request(
        service, {"num_smiles": 3, "seed": 1, "server": {"port": 9}, "run_type": "server"}
    )

    assert config.parameters.num_smiles == 3
    assert config.parameters.unique_molecules is True
    assert config.filter.smarts == ["[#6]"]


def test_request_sampling_settings_override_the_startup_configuration():
    service = _configured("Mol2Mol")
    config = parse_sampling_request(
        service,
        {
            "smiles": "CO",
            "parameters": {"unique_molecules": False, "sample_strategy": "beamsearch"},
            "filter": {"smarts": ["[#7]"]},
        },
    )

    assert config.parameters.unique_molecules is False
    assert config.filter.smarts == ["[#7]"]
    assert config.parameters.sample_strategy == "beamsearch"
    assert config.parameters.num_smiles == 5


def test_request_must_match_the_loaded_model():
    service = _configured("Reinvent")

    other_model = str(Path(__file__).with_name("test_tcp_server.py").resolve())
    with pytest.raises(ValueError, match="model_file does not match"):
        parse_sampling_request(service, {"parameters": {"model_file": other_model}})
    with pytest.raises(ValueError, match="smiles_file is not used"):
        parse_sampling_request(service, {"smiles_file": _MODEL_FILE})

    config = parse_sampling_request(service, {"target_smiles_path": "targets.smi"})
    assert config.parameters.target_smiles_path == "targets.smi"

    config = parse_sampling_request(service, {"sample_strategy": "beamsearch", "temperature": 0.2})
    assert config.parameters.sample_strategy == "beamsearch"
    assert config.parameters.temperature == 0.2

    with pytest.raises(ValueError, match="Input should be 'multinomial' or 'beamsearch'"):
        parse_sampling_request(service, {"sample_strategy": "greedy"})
    with pytest.raises(ValueError, match="Input should be greater than 0"):
        parse_sampling_request(service, {"temperature": -1})


def test_sample_uses_startup_values_only_when_the_call_omits_them(monkeypatch):
    from reinvent.servers import sampling_service as mod

    class Inner:
        def __init__(self):
            self.temperature = 1.0
            self.beam_size = 5

        def set_temperature(self, value):
            self.temperature = value

        def set_beam_size(self, value):
            self.beam_size = value

    class Sampler:
        def __init__(self):
            self.batch_size = 5
            self.sample_strategy = "multinomial"
            self.randomize_smiles = False
            self.isomeric = True
            self.model = type("Adapter", (), {"model": Inner()})()

    service = _configured("Mol2Mol")
    service.sampler = Sampler()
    service._startup_sample_strategy = "multinomial"
    service._startup_randomize_smiles = False
    service._startup_isomeric = True
    service._lock = threading.Lock()
    seen = {}
    applied = {}

    def _sample(**kwargs):
        seen.update(kwargs)
        applied.update(
            batch_size=service.sampler.batch_size,
            sample_strategy=service.sampler.sample_strategy,
            temperature=service.sampler.model.model.temperature,
            beam_size=service.sampler.model.model.beam_size,
        )
        return SampleResult([], [])

    monkeypatch.setattr(mod, "sample_molecules", _sample)

    parameters = service.parameters.model_dump()
    parameters.update(num_smiles=4, unique_molecules=False, sample_strategy="beamsearch", temperature=0.4)
    service.sample("CO", config=SamplingConfig(parameters=parameters, filter={"smarts": ["[#7]"]}))
    assert applied == {
        "batch_size": 4,
        "sample_strategy": "beamsearch",
        "temperature": 0.4,
        "beam_size": 4,
    }
    assert seen["filter_duplicate_and_invalid"] is False
    assert seen["smarts_to_remove"] == ["[#7]"]
    assert service.sampler.batch_size == 5
    assert service.sampler.sample_strategy == "multinomial"
    assert service.sampler.randomize_smiles is False
    assert service.sampler.isomeric is True
    assert service.sampler.model.model.temperature == 1.0
    assert service.sampler.model.model.beam_size == 5

    service.sample("CO")
    assert applied["batch_size"] == 5
    assert applied["sample_strategy"] == "multinomial"
    assert applied["temperature"] == 1.0
    assert service.sampler.batch_size == 5
    assert service.sampler.sample_strategy == "multinomial"
    assert service.sampler.model.model.temperature == 1.0
    assert seen["filter_duplicate_and_invalid"] is True
    assert seen["smarts_to_remove"] == ["[#6]"]


class _StereoFlag:
    def __init__(self, supports_stereochemistry):
        self.supports_stereochemistry = supports_stereochemistry


class _IsomericFlag:
    def __init__(self, isomeric_smiles):
        self.isomeric_smiles = isomeric_smiles


@pytest.mark.parametrize(
    "metadata",
    [{"supports_stereochemistry": True}, _StereoFlag(True)],
)
def test_model_stereochemistry_turns_isomeric_smiles_on(metadata):
    parameters = _IsomericFlag(False)
    _apply_stereochemistry_from_metadata(parameters, metadata)
    assert parameters.isomeric_smiles is True


@pytest.mark.parametrize(
    "metadata",
    [None, {}, {"supports_stereochemistry": False}, _StereoFlag(False)],
)
def test_missing_stereochemistry_leaves_isomeric_smiles_unchanged(metadata):
    parameters = _IsomericFlag(False)
    _apply_stereochemistry_from_metadata(parameters, metadata)
    assert parameters.isomeric_smiles is False


def test_requested_isomeric_smiles_stay_on():
    parameters = _IsomericFlag(True)
    _apply_stereochemistry_from_metadata(parameters, {"supports_stereochemistry": True})
    assert parameters.isomeric_smiles is True


def test_close_releases_the_model_and_rejects_later_samples():
    service = SamplingService.__new__(SamplingService)
    service.sampler = object()
    service.adapter = object()
    service.device = None
    service._lock = threading.Lock()

    with service:
        assert service.sampler is not None

    assert service.sampler is None
    assert service.adapter is None

    with pytest.raises(RuntimeError, match="sampling service is closed"):
        service.sample(None)
