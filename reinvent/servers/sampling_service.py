"""One loaded sampling model, used for many sampling requests."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from pydantic import ValidationError

from reinvent.runmodes.create_adapter import create_adapter
from reinvent.runmodes.samplers.run_sampling import (
    MODELS_NEEDING_INPUT,
    SampleResult,
    sample_molecules,
    validate_input_smiles,
)
from reinvent.runmodes.samplers.validation import SamplingConfig, SectionParameters
from reinvent.runmodes.setup_sampler import TRANSFORMERS, setup_sampler
from reinvent.runmodes.utils.helpers import set_torch_device
from reinvent.utils import extract_sections, get_tokens_from_vocabulary, read_config, read_smiles_csv_file
from reinvent.utils.helpers import set_seed

logger = logging.getLogger(__name__)

_SERVER_ONLY = {"smiles", "seed", "server", "run_type", "device", "tb_logdir", "json_out_config"}
_PARAMETER_FIELDS = set(SectionParameters.model_fields)
_SAMPLE_STRATEGIES = {"multinomial", "beamsearch"}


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
        self.smarts_to_remove = self.config.filter.smarts if self.config.filter else None

        logger.info("Loading sampling model %s", self.parameters.model_file)
        self.adapter, save_dict, self.model_type = create_adapter(
            self.parameters.model_file, "inference", self.device
        )
        logger.info("Using generator %s", self.model_type)
        _apply_stereochemistry_from_metadata(self.parameters, save_dict.get("metadata"))

        params = self.parameters.model_dump()
        params["batch_size"] = self.default_num_smiles
        self.sampler, _ = setup_sampler(self.model_type, params, self.adapter)
        self._startup_sample_strategy = self.sampler.sample_strategy
        self._startup_randomize_smiles = self.sampler.randomize_smiles
        self._startup_isomeric = self.sampler.isomeric
        self.allowed_tokens = get_tokens_from_vocabulary(self.adapter.vocabulary)
        self._lock = threading.Lock()

    def sample(
        self,
        smiles,
        num_smiles: int | None = None,
        seed: int | None = None,
        *,
        reporters=None,
        target_smilies: list | None = None,
        config: SamplingConfig | None = None,
    ) -> SampleResult:
        """Sample molecules for one request.

        ``smiles`` is the input that ``smiles_file`` supplies in a standalone
        run: the scaffold for LibInvent, the warheads for LinkInvent, or the
        peptide for PepInvent. Reinvent ignores it. ``num_smiles`` defaults to
        the configuration. ``seed``, when set, resets the process random
        generators before this sample. ``config`` is the sampling configuration
        for this call; omitted, the startup configuration is used.
        ``reporters`` and ``target_smilies`` are the optional analyses used by
        a standalone run.
        """

        if self.sampler is None:
            raise RuntimeError("sampling service is closed")

        # Use the request configuration if provided, otherwise use the startup configuration
        sampling = config if config is not None else getattr(self, "config", None)
        if sampling is None:
            parameters = self.parameters
            smarts_to_remove = getattr(self, "smarts_to_remove", None)
        else:
            parameters = sampling.parameters
            smarts_to_remove = sampling.filter.smarts if sampling.filter else None
        input_smilies = self._input_smilies(smiles)
        resolved_targets = self._target_smilies(target_smilies, parameters)

        # Ensure the request is for at least 1 molecule
        fallback = getattr(parameters, "num_smiles", None)
        if fallback is None:
            fallback = getattr(self, "default_num_smiles", 1)
        count = _positive_int(num_smiles, fallback)
        if seed is not None:
            seed = _non_negative_int(seed, "seed")

        with self._lock:
            if self.sampler is None:
                raise RuntimeError("sampling service is closed")

            if seed is not None:
                set_seed(seed)

            original = self._sampler_state()
            try:
                self._apply_sampler_settings(count, parameters)
                return sample_molecules(
                    sampler=self.sampler,
                    model_type=self.model_type,
                    input_smilies=input_smilies,
                    filter_duplicate_and_invalid=parameters.unique_molecules,
                    smarts_to_remove=smarts_to_remove,
                    reporters=reporters,
                    target_smilies=resolved_targets,
                )
            finally:
                if self.sampler is not None:
                    self._restore_sampler_state(original)

    def close(self) -> None:
        """Release the loaded model."""

        lock = getattr(self, "_lock", None)

        if lock is None:
            self._release_model()
            return

        with lock:
            self._release_model()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _release_model(self) -> None:
        self.sampler = None
        self.adapter = None
        device = getattr(self, "device", None)

        if getattr(device, "type", None) == "cuda":
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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

    def _target_smilies(self, target_smilies: list | None, parameters):
        if target_smilies is not None:
            return target_smilies

        path = getattr(parameters, "target_smiles_path", "") or ""

        if not path:
            return None

        if self.model_type != "Mol2Mol":
            raise ValueError("target_smiles_path is only used by Mol2Mol")

        return read_smiles_csv_file(path, 0, self.allowed_tokens)

    def _sampler_state(self) -> dict:
        state = {
            "batch_size": self.sampler.batch_size,
            "sample_strategy": getattr(self.sampler, "sample_strategy", None),
            "randomize_smiles": getattr(self.sampler, "randomize_smiles", None),
            "isomeric": getattr(self.sampler, "isomeric", None),
        }
        model = self._generator_model()

        if model is not None:
            if hasattr(model, "temperature"):
                state["temperature"] = model.temperature
            if hasattr(model, "beam_size"):
                state["beam_size"] = model.beam_size

        return state

    def _restore_sampler_state(self, state: dict) -> None:
        self.sampler.batch_size = state["batch_size"]
        self.sampler.sample_strategy = state["sample_strategy"]
        self.sampler.randomize_smiles = state["randomize_smiles"]
        self.sampler.isomeric = state["isomeric"]
        model = self._generator_model()

        if model is None:
            return

        if "temperature" in state:
            model.set_temperature(state["temperature"])
        if "beam_size" in state:
            model.set_beam_size(state["beam_size"])

    def _generator_model(self):
        adapter = getattr(self.sampler, "model", None)
        return getattr(adapter, "model", None)

    def _apply_sampler_settings(self, batch_size: int, parameters) -> None:
        """Apply one sampling configuration to the shared sampler."""

        self.sampler.batch_size = batch_size
        strategy = getattr(parameters, "sample_strategy", None)

        if strategy is not None:
            _check_strategy(strategy)

        if self.model_type in TRANSFORMERS:
            startup = getattr(self, "_startup_sample_strategy", self.sampler.sample_strategy)
            self.sampler.sample_strategy = strategy or startup
            self.sampler.randomize_smiles = False
            self.sampler.isomeric = True
            temperature = getattr(parameters, "temperature", None)

            if temperature is not None:
                _check_temperature(temperature)
                self.sampler.model.model.set_temperature(temperature)

            if self.sampler.sample_strategy == "beamsearch":
                if batch_size > 300:
                    logger.warning("Sampling with beam search may be very slow")

                self.sampler.model.model.set_beam_size(batch_size)

            return

        self.sampler.sample_strategy = getattr(
            self, "_startup_sample_strategy", self.sampler.sample_strategy
        )
        randomize = getattr(parameters, "randomize_smiles", None)
        if randomize is None:
            randomize = getattr(
                self, "_startup_randomize_smiles", getattr(self.sampler, "randomize_smiles", True)
            )
        self.sampler.randomize_smiles = randomize
        isomeric = getattr(parameters, "isomeric_smiles", None)
        if isomeric is None:
            isomeric = getattr(self, "_startup_isomeric", getattr(self.sampler, "isomeric", False))
        self.sampler.isomeric = isomeric
        temperature = getattr(parameters, "temperature", None)

        if temperature is not None:
            _check_temperature(temperature)


def parse_sampling_request(service, request: dict) -> SamplingConfig:
    """Parse a request as a sampling config after removing server-only fields.

    Omitted settings keep the values from the startup configuration. Settings
    that do not apply to the loaded generator are rejected.
    """

    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")

    request = dict(request)

    for key in _SERVER_ONLY:
        request.pop(key, None)

    parameters = request.pop("parameters", None)
    if parameters is None:
        parameters = {}
    elif not isinstance(parameters, dict):
        raise ValueError("parameters must be an dictionary")
    else:
        parameters = dict(parameters)

    # Handle simpler flat requests (e.g., with num_smiles at the top level)
    for key in list(request):
        if key not in _PARAMETER_FIELDS:
            continue
        if key in parameters:
            raise ValueError(f"{key} is set both at the top level and under parameters")
        parameters[key] = request.pop(key)

    # Merge parameters with the startup configuration
    provided = set(parameters)
    merged_parameters = service.parameters.model_dump()
    merged_parameters.update(parameters)
    merged: dict = {"parameters": merged_parameters}

    # Take filters from request, if any, or from the startup configuration
    if "filter" in request:
        merged["filter"] = request.pop("filter")
    elif service.config.filter is not None:
        merged["filter"] = service.config.filter.model_dump()

    # Take responders from request, if any, or from the startup configuration
    if "responder" in request:
        merged["responder"] = request.pop("responder")
    elif service.config.responder is not None:
        merged["responder"] = service.config.responder.model_dump()

    # Validate the merged configuration as a SamplingConfig object
    try:
        config = SamplingConfig(**merged)
    except ValidationError as exc:
        raise ValueError(_format_validation_error(exc)) from exc

    # Check consistency between the merged configuration and the startup configuration
    _check_parsed_request(service, provided, config)
    return config


def _check_parsed_request(service, provided: set, config: SamplingConfig) -> None:
    parameters = config.parameters

    if "model_file" in provided and not _same_model_file(parameters.model_file, service.parameters.model_file):
        raise ValueError("model_file does not match the loaded model")

    if "smiles_file" in provided and parameters.smiles_file:
        raise ValueError("smiles_file is not used by the sampling server; pass smiles in the request")

    if "sample_strategy" in provided:
        _check_strategy(parameters.sample_strategy)

    if "temperature" in provided:
        _check_temperature(parameters.temperature)

    if (
        "randomize_smiles" in provided
        and parameters.randomize_smiles
        and service.model_type in TRANSFORMERS
    ):
        logger.warning(
            "randomize_smiles was set to True but the model was not trained "
            "with randomized SMILES. Setting randomize_smiles to False."
        )


def _apply_stereochemistry_from_metadata(parameters, metadata) -> None:
    """Turn isomeric SMILES on when the loaded model was trained with stereo.

    The sampling configuration stays unchanged when it already asks for
    isomeric SMILES, or when the model metadata does not support them.
    """

    if isinstance(metadata, dict):
        supports_stereochemistry = metadata.get("supports_stereochemistry", False)
    else:
        supports_stereochemistry = getattr(metadata, "supports_stereochemistry", False)

    if supports_stereochemistry and not parameters.isomeric_smiles:
        logger.info(
            "Overriding isomeric_smiles=True from model metadata (supports_stereochemistry)"
        )
        parameters.isomeric_smiles = True


def _check_strategy(sample_strategy) -> None:
    if sample_strategy is None:
        return

    if sample_strategy not in _SAMPLE_STRATEGIES:
        raise ValueError("sample_strategy must be multinomial or beamsearch")


def _check_temperature(temperature) -> None:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError("temperature must be a positive number")


def _same_model_file(requested: str, loaded: str) -> bool:
    if requested == loaded:
        return True

    requested_path = Path(requested)
    loaded_path = Path(loaded)

    if requested_path.exists() and loaded_path.exists():
        return requested_path.resolve() == loaded_path.resolve()

    return False


def _format_validation_error(exc: ValidationError) -> str:
    messages = []

    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = error.get("msg", "invalid value")
        messages.append(f"{location}: {message}" if location else message)

    return "; ".join(messages) or "invalid sampling config"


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


def _non_negative_int(value, name: str) -> int | None:
    """Return value when it is a non-negative integer. None stays unset."""

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")

    return value
