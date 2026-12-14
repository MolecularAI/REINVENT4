from dataclasses import dataclass
from typing import List, Dict, Optional

import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors
import numpy as np

from reinvent.scoring.compute_scores import compute_component_scores, compute_transform
from reinvent.runmodes.samplers.sampler import validate_smiles
from reinvent.models.model_factory.sample_batch import SmilesState
from reinvent_plugins.components.component_results import (
    ComponentResults,
    SmilesAssociatedComponentResults,
    SmilesResult,
)

SMILIES = [
    "O=C(C)Oc1ccccc1C(=O)O",
    "O=S(=O)(c3ccc(n1nc(cc1c2ccc(cc2)C)C(F)(F)F)cc3)N",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
    "CN1C2CCC1C(C(C2)OC(=O)C3=CC=CC=C3)C(=O)OC",
    "CCC",
    "CCCCX",  # invalid
    "CC1=C(C(=O)N(N1C)C2=CC=CC=C2)N(C)CS(=O)(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CN1C2CCC1C(C(C2)OC(=O)C3=CC=CC=C3)C(=O)OC",  # duplicate
    "c1ccccc1c",  # invalid
    "c1cccc1N",  # invalid
    "C1CN(CCN1)C2=NC3=CC=CC=C3OC4=C2C=C(C=C4)Cl",
    "CC(C1CCC(C(O1)OC2C(CC(C(C2O)OC3C(C(C(CO3)(C)O)NC)O)N)N)N)NC",
    "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",  # duplicate
]

# NOTE: validation also canonicalizes the SMILES
VALIDATED_SMILIES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C",
    "CCC",
    "CCCCX",
    "Cc1c(N(C)CS(=O)(=O)O)c(=O)n(-c2ccccc2)n1C",
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "COC(=O)C1C(OC(=O)c2ccccc2)CC2CCC1N2C",
    "c1ccccc1c",
    "c1cccc1N",
    "Clc1ccc2c(c1)C(N1CCNCC1)=Nc1ccccc1O2",
    "CNC(C)C1CCC(N)C(OC2C(N)CC(N)C(OC3OCC(C)(O)C(NC)C3O)C2O)O1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
]

STATES = np.array(
    [
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.INVALID,
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.DUPLICATE,
        SmilesState.INVALID,
        SmilesState.INVALID,
        SmilesState.VALID,
        SmilesState.VALID,
        SmilesState.DUPLICATE,
    ]
)


def scoring_function(smilies):
    scores = []

    for smiles in smilies:
        try:
            mol = Chem.MolFromSmiles(smiles)
            score = Descriptors.MolWt(mol)
        except ValueError:
            score = np.nan

        scores.append(score)

    return ComponentResults([np.array(scores, dtype=float)])


# there is another test in runmodes
def test_validate_smiles():
    mols = [Chem.MolFromSmiles(smiles, sanitize=False) if smiles else None for smiles in SMILIES]

    validated_smilies, states = validate_smiles(mols, SMILIES)

    assert validated_smilies == VALIDATED_SMILIES
    assert (states == STATES).all()


def test_compute_scores():
    mols = [Chem.MolFromSmiles(smiles, sanitize=False) if smiles else None for smiles in SMILIES]

    validated_smilies, states = validate_smiles(mols, SMILIES)

    cache = {}
    invalid_mask = np.where(states == SmilesState.INVALID, False, True)
    duplicate_mask = np.where(states == SmilesState.DUPLICATE, False, True)

    component_results = compute_component_scores(
        validated_smilies, scoring_function, cache, invalid_mask & duplicate_mask
    )
    np.testing.assert_almost_equal(
        list(zip(*component_results.fetch_scores(validated_smilies)))[0],
        np.array(
            [
                180.159,
                381.379,
                206.285,
                303.358,
                44.097,
                0.0,
                311.363,
                194.194,
                303.358,
                0.0,
                0.0,
                313.788,
                477.603,
                206.285,
            ]
        ),
    )


def test_compute_scores_duplicates_in_cache():
    DUPLICATES = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    ]
    cache = {smiles: SmilesResult(score=(100.0,)) for smiles in DUPLICATES}
    mask = np.array([True, True, True])

    # the scoring function should never be called
    component_results = compute_component_scores(DUPLICATES, None, cache, mask)

    np.testing.assert_almost_equal(
        list(zip(*component_results.fetch_scores(DUPLICATES)))[0], np.array([100.0, 100.0, 100.0])
    )


def test_compute_scores_duplicates_not_in_cache():
    DUPLICATES = ["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)O"]
    cache = {}
    mask = np.array([True, False, False])

    # the scoring function should eval fist component only
    component_results = compute_component_scores(DUPLICATES, scoring_function, cache, mask)

    np.testing.assert_almost_equal(
        list(zip(*component_results.fetch_scores(DUPLICATES)))[0],
        np.array(
            [
                180.159,
                180.159,
                180.159,
            ]
        ),
    )


def test_compute_component_scores_with_index_smiles_and_duplicates():
    smilies = ["CCO", "CCN", "CCO", "CCC"]  # duplicates, e.g. same linkers in LinkInvent
    index_smiles = ["CCON", "CCNN", "CCOO", "CCCC"]  # unique, representing full molecules
    filter_mask = np.array([True, True, True, True])
    cache = {}

    component_results = compute_component_scores(
        smilies, scoring_function, cache, filter_mask, index_smiles=index_smiles
    )
    np.testing.assert_almost_equal(
        list(zip(*component_results.fetch_scores(index_smiles)))[0],
        np.array(
            [
                46.069,
                45.085,
                46.069,
                44.097,
            ]
        ),
    )

    assert set(component_results.data.keys()) == {
        "CCON",
        "CCNN",
        "CCOO",
        "CCCC",
    }  # cehck all are scored


def test_fetch_scores_returns_nan_for_missing_smiles():
    component_results = ComponentResults(scores=[np.array([0.5, 0.7])])
    smiles_associated = SmilesAssociatedComponentResults(component_results, smiles=["A", "B"])

    # "X" was never scored -> NaN, and ordering is preserved
    scores = smiles_associated.fetch_scores(["A", "X", "B"], transpose=True)[0]

    assert scores[0] == pytest.approx(0.5)
    assert np.isnan(scores[1])
    assert scores[2] == pytest.approx(0.7)


def test_fetch_metadata_returns_none_for_missing_smiles():
    component_results = ComponentResults(
        scores=[np.array([0.5, 0.7])], metadata={"prop": ["a", "b"]}
    )
    smiles_associated = SmilesAssociatedComponentResults(component_results, smiles=["A", "B"])

    # "X" was never scored -> None, and ordering is preserved
    metadata = smiles_associated.fetch_metadata(["A", "X", "B"])

    assert metadata == {"prop": ["a", None, "b"]}


def test_fragment_scores_reuse_full_molecule_cache(mocker):
    scorer = mocker.Mock(spec=scoring_function, side_effect=scoring_function)
    fragments = ["CCO", "CCO"]
    full_smiles = ["CCON", "CCOO"]
    mask = np.array([True, True])
    cache = {}

    compute_component_scores(fragments, scorer, cache, mask, index_smiles=full_smiles)
    results = compute_component_scores(
        fragments[::-1], scorer, cache, mask, index_smiles=full_smiles[::-1]
    )

    scorer.assert_called_once_with(fragments)
    assert set(cache) == set(full_smiles)
    np.testing.assert_allclose(results.fetch_scores(full_smiles), [[46.069], [46.069]])


def test_fragment_cache_does_not_confuse_fragment_with_full_molecule(mocker):
    scorer = mocker.Mock(spec=scoring_function, side_effect=scoring_function)
    cache = {"CCO": SmilesResult(score=(123.0,))}

    results = compute_component_scores(
        ["CCO"], scorer, cache, np.array([True]), index_smiles=["CCON"]
    )

    scorer.assert_called_once_with(["CCO"])
    np.testing.assert_allclose(results.fetch_scores(["CCON"]), [[46.069]])
    assert cache["CCO"].score == (123.0,)


@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize("pre_cached", [True, False])
def test_shared_fragment_mask_is_associated_with_full_molecule(use_cache, pre_cached, mocker):
    scorer = mocker.Mock(spec=scoring_function, side_effect=scoring_function)
    cache = {"CCON": SmilesResult(score=(46.069,))} if pre_cached else {}
    if not use_cache:
        cache = None

    results = compute_component_scores(
        ["CCO", "CCO"], scorer, cache, np.array([True, False]), index_smiles=["CCON", "CCOO"]
    )

    np.testing.assert_allclose(results.fetch_scores(["CCON", "CCOO"]), [[46.069], [0.0]])
    assert "CCOO" not in (cache or {})
    if use_cache and pre_cached:
        scorer.assert_not_called()
    else:
        scorer.assert_called_once_with(["CCO"])


@pytest.mark.parametrize("pre_cached", [True, False])
def test_duplicate_full_molecule_keeps_unmasked_fragment_score(pre_cached, mocker):
    scorer = mocker.Mock(spec=scoring_function, side_effect=scoring_function)
    cache = {"CCON": SmilesResult(score=(46.069,))} if pre_cached else {}

    results = compute_component_scores(
        ["CCO", "CCO"], scorer, cache, np.array([True, False]), index_smiles=["CCON", "CCON"]
    )

    np.testing.assert_allclose(results.fetch_scores(["CCON", "CCON"]), [[46.069], [46.069]])


def test_fragment_cache_preserves_multiple_endpoints_and_metadata(mocker):
    scorer = mocker.Mock(
        number_of_endpoints=2,
        metadata_keys=("source",),
        return_value=ComponentResults(
            scores=[np.array([1.0, np.nan]), np.array([2.0, 3.0])],
            metadata={"source": ["first", "second"]},
        ),
    )
    full_smiles = ["CCON", "CCOO"]
    cache = {}
    mask = np.array([True, True])
    compute_component_scores(["CCO", "CCO"], scorer, cache, mask, index_smiles=full_smiles)
    results = compute_component_scores(
        ["CCO", "CCO"], scorer, cache, mask, index_smiles=full_smiles[::-1]
    )

    scorer.assert_called_once()
    np.testing.assert_allclose(
        results.fetch_scores(full_smiles[::-1]), [[np.nan, 3.0], [1.0, 2.0]], equal_nan=True
    )
    assert results.fetch_metadata(full_smiles[::-1]) == {"source": ["second", "first"]}


@pytest.mark.parametrize("fragments, full_smiles", [([], []), (["CCO", "CCO"], ["CCON", "CCOO"])])
def test_fragment_scores_empty_or_all_masked(fragments, full_smiles, mocker):
    scorer = mocker.Mock(number_of_endpoints=2, metadata_keys=())
    cache = {}
    results = compute_component_scores(
        fragments, scorer, cache, np.zeros(len(fragments), dtype=bool), index_smiles=full_smiles
    )

    scorer.assert_not_called()
    assert cache == {}
    assert results.fetch_scores(full_smiles) == [(0.0, 0.0)] * len(full_smiles)
