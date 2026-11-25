"""Input checks for a sampling server, without loading a model."""

import pytest

from reinvent.runmodes.samplers.run_sampling import MODELS_NEEDING_INPUT
from reinvent.servers.sampling_service import SamplingService, _positive_int, _with_default_num_smiles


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
