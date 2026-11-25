"""Sample SMILES from a model

LibInvent, LinkInvent and Mol2Mol need input SMILES while Reinvent does not.
The output is a list of SMILES including the fragments where applicable and
the negative log likelihood if requested.
"""

__all__ = ["run_sampling"]
import logging

from torch.utils.tensorboard import SummaryWriter
import numpy as np
import torch

from reinvent.runmodes import create_adapter
from reinvent.runmodes.samplers.reports import (
    SamplingTBReporter,
    SamplingRemoteReporter,
)
from reinvent.utils import get_reporter, read_smiles_csv_file, get_tokens_from_vocabulary
from reinvent.utils.config_parse import validate_tokens
from reinvent.runmodes.setup_sampler import setup_sampler
from reinvent.models.model_factory.sample_batch import SampleBatch, SmilesState
from reinvent.chemistry import conversions
from reinvent.scoring import Scorer
from reinvent.runmodes.samplers.pepinvent import PepinventSampler
from reinvent_plugins.normalizers.rdkit_smiles import normalize
from .validation import SamplingConfig

logger = logging.getLogger(__name__)

HEADERS = {
    "Reinvent": ("SMILES", "SMILES_state", "NLL"),
    "Libinvent": ("SMILES", "SMILES_state", "Scaffold", "R-groups", "NLL"),
    "Linkinvent": ("SMILES", "SMILES_state", "Warheads", "Linker", "NLL"),
    "LibinventTransformer": ("SMILES", "SMILES_state", "Scaffold", "R-groups", "NLL"),
    "LinkinventTransformer": ("SMILES", "SMILES_state", "Warheads", "Linker", "NLL"),
    "Mol2Mol": ("SMILES", "SMILES_state", "Input_SMILES", "Tanimoto", "NLL"),
    "Pepinvent": ("SMILES", "SMILES_state", "Masked_input_peptide", "Fillers", "NLL"),
}

FRAGMENT_GENERATORS = [
    "Libinvent",
    "Linkinvent",
    "LinkinventTransformer",
    "LibinventTransformer",
    "Pepinvent",
]

MODELS_NEEDING_INPUT = set(FRAGMENT_GENERATORS) | {"Mol2Mol"}


def draw_sample(sampler, input_smilies):
    """Sample under no_grad. input_smilies is None for Reinvent."""

    with torch.no_grad():
        return sampler.sample(input_smilies)


def normalize_libinvent(sampled: SampleBatch) -> None:
    sampled.smilies = normalize(sampled.smilies, keep_all=True)


def mol2mol_indices(sampled: SampleBatch):
    return conversions.smiles_to_mols_and_indices(sampled.items2)


def mol2mol_tanimoto(sampler, input_smilies, sampled: SampleBatch, valid_idxs) -> list:
    scores = [-1] * len(sampled.items2)
    valid_scores = sampler.calculate_tanimoto(input_smilies, sampled.items2)

    for i, j in enumerate(valid_idxs):
        scores[j] = valid_scores[i]

    return scores


def apply_sample_filters(sampled: SampleBatch, unique_molecules: bool, smarts: list | None):
    """Drop invalid SMILES and optional SMARTS matches. Returns a new batch."""

    if unique_molecules:
        n = len(sampled.smilies)
        sampled = filter_valid(sampled)
        logger.info(f"Removed {n - len(sampled.smilies)} invalid SMILES")

    if smarts:
        n = len(sampled.smilies)
        sampled = filter_by_pattern(sampled, smarts)
        logger.info(f"Removed {n - len(sampled.smilies)} SMILES matching a filter pattern")

    return sampled


def build_records(sampled: SampleBatch, model_type: str, scores: list, pre_states, unique_molecules: bool):
    """Build CSV rows for a sampled batch. Headers are a copy, not the global table."""

    nlls = [round(nll, 2) for nll in sampled.nlls.cpu().tolist()]
    states = [state.value for state in sampled.states]
    headers = list(HEADERS[model_type])

    if model_type == "Reinvent":
        rows = list(zip(sampled.smilies, states, nlls))
    elif model_type in FRAGMENT_GENERATORS:
        if model_type == "Pepinvent":
            filler_headers, filler_columns = PepinventSampler.split_fillers(sampled)
            headers.extend(filler_headers)
            rows = list(
                zip(
                    sampled.smilies,
                    states,
                    sampled.items1,
                    sampled.items2,
                    nlls,
                    *filler_columns,
                )
            )
        else:
            rows = list(zip(sampled.smilies, states, sampled.items1, sampled.items2, nlls))
    elif model_type == "Mol2Mol":
        tanimoto = list(scores)

        if unique_molecules:
            mask_idx = np.nonzero(pre_states == SmilesState.VALID)[0]
            tanimoto = [scores[i] for i in mask_idx]

        rows = list(zip(sampled.smilies, states, sampled.items1, tanimoto, nlls))
    else:
        raise RuntimeError(f"Unsupported model type {model_type}")

    return headers, rows


def molecules_from_records(headers, rows) -> list[dict]:
    return [{key: _jsonable(value) for key, value in zip(headers, row)} for row in rows]


def sample_molecules(sampler, model_type: str, input_smilies, unique_molecules: bool, smarts: list | None):
    """Sample, normalize, filter, and return molecule records.

    The model and sampler are supplied by the caller and are not loaded here.
    """

    sampled = draw_sample(sampler, input_smilies)

    if model_type == "Libinvent":
        normalize_libinvent(sampled)

    scores = [-1] * len(sampled.items2)

    if model_type == "Mol2Mol":
        _, valid_idxs = mol2mol_indices(sampled)
        scores = mol2mol_tanimoto(sampler, input_smilies, sampled, valid_idxs)

    pre_states = np.array(sampled.states)
    filtered = apply_sample_filters(sampled, unique_molecules, smarts)
    headers, rows = build_records(filtered, model_type, scores, pre_states, unique_molecules)
    return molecules_from_records(headers, rows)


def validate_input_smiles(smilies: list[str], allowed_tokens) -> list[str]:
    """Token-check SMILES the same way read_smiles_csv_file checks one column."""

    checked = []

    for smiles in smilies:
        smiles = smiles.strip()

        if not smiles or smiles.startswith("#"):
            continue

        if "|" in allowed_tokens[0] or "|" in allowed_tokens[1]:
            smiles = smiles.replace(".", "|")

        validate_tokens(smiles, allowed_tokens)
        checked.append(smiles)

    return checked


def _jsonable(value):
    if value is None or isinstance(value, (str, int, float)):
        return value

    if hasattr(value, "item"):
        return value.item()

    return str(value)


def run_sampling(
    input_config: dict, device, tb_logdir: str, write_config: str = None, *args, **kwargs
):
    """Sampling run setup"""

    logger.info("Starting Sampling")

    config = SamplingConfig(**input_config)
    parameters = config.parameters
    smiles_output_filename = parameters.output_file

    agent_model_filename = parameters.model_file
    adapter, _, model_type = create_adapter(agent_model_filename, "inference", device)

    logger.info(f"Using generator {model_type}")
    logger.info(f"Writing sampled SMILES to CSV file {smiles_output_filename}")

    # number of smiles to be generated for each input; consistent with batch_size parameter as used in RL
    # different from batch size used in dataloader which affect cuda memory
    params = parameters.model_dump()
    params["batch_size"] = parameters.num_smiles
    sampler, batch_size = setup_sampler(model_type, params, adapter)

    try:
        smiles_input_filename = parameters.smiles_file
    except KeyError:
        smiles_input_filename = None

    input_smilies = None
    num_input_smilies = 1

    if smiles_input_filename:
        allowed_tokens = get_tokens_from_vocabulary(adapter.vocabulary)
        input_smilies = read_smiles_csv_file(smiles_input_filename, 0, allowed_tokens)
        num_input_smilies = len(input_smilies)

    num_total_smilies = parameters.num_smiles * num_input_smilies

    logger.info(f"Sampling {num_total_smilies} SMILES from model {agent_model_filename}")

    # NOTE: for beamsearch the batch size determines the beam size
    if model_type == "Mol2Mol" and parameters.sample_strategy == "beamsearch":
        if parameters.num_smiles > 300:
            logger.warning(f"Sampling with beam search may be very slow")

    if callable(write_config):
        write_config(config.model_dump())

    sampled = draw_sample(sampler, input_smilies)

    # FIXME: remove atom map numbers from SMILES in chemistry code
    if model_type == "Libinvent":
        normalize_libinvent(sampled)

    scores = [-1] * len(sampled.items2)
    kwargs = {}

    if model_type == "Mol2Mol":
        # compute Tanimoto similarity between generated compounds and input compounds; return largest
        _, valid_idxs = mol2mol_indices(sampled)
        scores = mol2mol_tanimoto(sampler, input_smilies, sampled, valid_idxs)

        kwargs = {"Tanimoto": scores}

    reporters = setup_reporters(tb_logdir)

    for reporter in reporters:
        reporter.submit(sampled, **kwargs)

    pre_states = np.array(sampled.states)
    smarts = config.filter.smarts if config.filter else None

    if parameters.unique_molecules:
        n = len(sampled.smilies)
        sampled = filter_valid(sampled)
        logger.info(f"Removed {n - len(sampled.smilies)} invalid SMILES")

    if smarts:
        n = len(sampled.smilies)
        sampled = filter_by_pattern(sampled, smarts)
        logger.info(f"Removed {n - len(sampled.smilies)} SMILES matching a filter pattern")

    headers, records = build_records(
        sampled, model_type, scores, pre_states, parameters.unique_molecules
    )

    if model_type == "Mol2Mol" and parameters.target_smiles_path:
        allowed_tokens = get_tokens_from_vocabulary(adapter.vocabulary)
        target_smilies = read_smiles_csv_file(parameters.target_smiles_path, 0, allowed_tokens)

        if len(target_smilies) > 0:
            target_input, target, tanimoto, target_nlls = sampler.check_nll(
                input_smilies, target_smilies
            )

            with open(parameters.target_nll_file, "w") as fh:
                write_csv(fh, HEADERS[model_type], zip(target_input, target, tanimoto, target_nlls))

    with open(smiles_output_filename, "w") as fh:
        write_csv(fh, headers, records)


def filter_valid(sampled: SampleBatch) -> SampleBatch:
    """Filter out valid SMILES and associated data, which is unique as well

    :param sampled: sample batch
    :returns: filtered sample batch
    """

    state = np.array(sampled.states)
    mask_idx = state == SmilesState.VALID

    return filter_wanted_samples(sampled, mask_idx)


def filter_by_pattern(sampled: SampleBatch, patterns: list) -> SampleBatch:
    """Filter out SMILES and associated data, which is unique as well

    :param sampled: sample batch
    :return:
    """

    config = dict(
        type="geometric_mean",
        filename=None,
        component=[
            {"custom_alerts": {"endpoint": [{"name": "Alerts", "params": {"smarts": patterns}}]}}
        ],
    )

    custom_alerts = Scorer(config)
    size = len(sampled.smilies)
    score_results = custom_alerts(sampled.smilies, np.ones(size), np.ones(size), None)
    mask_idx = np.where(score_results.total_scores == 0, False, True)

    return filter_wanted_samples(sampled, mask_idx)


def filter_wanted_samples(sampled: SampleBatch, mask_idx: np.array):
    # For Reinvent, items1 is None
    items1 = list(np.array(sampled.items1)[mask_idx]) if sampled.items1 else None
    items2 = list(np.array(sampled.items2)[mask_idx])

    nlls = sampled.nlls[mask_idx]

    smilies = list(np.array(sampled.smilies)[mask_idx])
    states = sampled.states[mask_idx]

    return SampleBatch(items1, items2, nlls, smilies, states)


def write_csv(fh, headers, records):
    fh.write(",".join(headers) + "\n")

    for items in records:
        line = ",".join([str(item) for item in items])
        fh.write(f"{line}\n")


def setup_reporters(tb_logdir):
    """Set up reporters

    Choices: CSV (SMILES), TensorBoard, remote
    """

    reporters = []
    remote_reporter = get_reporter()
    tb_reporter = None

    if tb_logdir:
        tb_reporter = SummaryWriter(log_dir=tb_logdir)

    for kls, reporter in (SamplingTBReporter, tb_reporter), (
        SamplingRemoteReporter,
        remote_reporter,
    ):
        if reporter:
            reporters.append(kls(reporter))

    return reporters
