"""One loaded sampling model, used for many sampling requests."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from reinvent.runmodes.create_adapter import create_adapter
from reinvent.runmodes.samplers.run_sampling import (
    MODELS_NEEDING_INPUT,
    sample_molecules,
    validate_input_smiles,
)
from reinvent.runmodes.samplers.validation import SamplingConfig
from reinvent.runmodes.setup_sampler import TRANSFORMERS, setup_sampler
from reinvent.runmodes.utils.helpers import set_torch_device
from reinvent.utils import extract_sections, get_tokens_from_vocabulary, read_config

logger = logging.getLogger(__name__)


class SamplingService:
    """Sampling configuration and model kept for the life of the process."""

    def __init__(self, config_path: str | Path | None = None, *, sections: dict | None = None, device=None):
        if config_path is not None:
            config_path = Path(config_path)
            raw = read_config(config_path, config_path.suffix.lstrip(".") or "json")
            device = set_torch_device(None, raw.get("device") or "cpu")
            sections = extract_sections(raw)

        if sections is None:
            raise ValueError("a sampling config is required")

        sections = {key: value for key, value in sections.items() if key != "server"}
        sections = _with_default_num_smiles(sections)
        self.device = device if device is not None else set_torch_device(None, "cpu")
        self.config = SamplingConfig(**sections)
        self.parameters = self.config.parameters
        self.default_num_smiles = self.parameters.num_smiles
        self.smarts = self.config.filter.smarts if self.config.filter else None

        logger.info("Loading sampling model %s", self.parameters.model_file)
        self.adapter, _, self.model_type = create_adapter(
            self.parameters.model_file, "inference", self.device
        )
        logger.info("Using generator %s", self.model_type)

        params = self.parameters.model_dump()
        params["batch_size"] = self.default_num_smiles
        self.sampler, _ = setup_sampler(self.model_type, params, self.adapter)
        self.allowed_tokens = get_tokens_from_vocabulary(self.adapter.vocabulary)
        self._lock = threading.Lock()

    def sample(self, smiles, num_smiles: int | None = None) -> list[dict]:
        """Sample N molecules for the given input.

        'smiles' is a input that plays the role of 'smiles_file' in the standalonge
        run. It may define the scaffold for LibInvent sampling, 
        of the warhead for LinkInvent sampling, or the peptide for PepInvent sampling. 
        Reinvent sampling ignores it.
        num_smiles defaults to the value in the startup JSON.
        """

        count = _positive_int(num_smiles, self.default_num_smiles)
        input_smilies = self._input_smilies(smiles)

        with self._lock:
            self.sampler.batch_size = count

            if (
                self.model_type in TRANSFORMERS
                and self.sampler.sample_strategy == "beamsearch"
            ):
                if count > 300:
                    logger.warning("Sampling with beam search may be very slow")

                self.sampler.model.model.set_beam_size(count)

            return sample_molecules(
                self.sampler,
                self.model_type,
                input_smilies,
                self.parameters.unique_molecules,
                self.smarts,
            )

    def _input_smilies(self, smiles):
        if self.model_type not in MODELS_NEEDING_INPUT:
            return None

        if smiles is None or smiles == "":
            raise ValueError("smiles is required for this model")

        if isinstance(smiles, str):
            smiles = [smiles]

        if not isinstance(smiles, list) or any(not isinstance(item, str) for item in smiles):
            raise ValueError("smiles must be a SMILES string or a list of SMILES strings")

        checked = validate_input_smiles(smiles, self.allowed_tokens)

        if not checked:
            raise ValueError("smiles is required for this model")

        return checked


def _with_default_num_smiles(sections: dict, default: int = 1) -> dict:
    """Use ``default`` when the sampling section does not set ``num_smiles``."""

    parameters = sections.get("parameters")
    if not isinstance(parameters, dict) or parameters.get("num_smiles") is not None:
        return sections

    parameters = dict(parameters)
    parameters["num_smiles"] = default
    return {**sections, "parameters": parameters}


def _positive_int(value, default: int) -> int:
    if value is None:
        return default

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("num_smiles must be a positive integer")

    return value
