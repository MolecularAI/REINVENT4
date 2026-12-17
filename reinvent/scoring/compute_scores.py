"""Compute the scores and the transformed scores"""

__all__ = ["compute_transform"]

from typing import List, Tuple, Callable, Optional
import logging

import numpy as np

from reinvent_plugins.components.component_results import (
    ComponentResults,
    SmilesAssociatedComponentResults,
)
from .results import TransformResults

logger = logging.getLogger(__name__)
SCORE_FUNC = Callable[[List[str]], ComponentResults]


def compute_component_scores(
    smilies: List[str],
    scoring_function: SCORE_FUNC,
    cache,
    filter_mask: Optional[np.ndarray[bool]],
    index_smiles: Optional[List[str]] = None,
) -> SmilesAssociatedComponentResults:
    """Compute a single component's scores and cache the results

    The mask filters out all SMILES unwanted for score computation: SMILES not
    passing a previous filter, invalid SMILES.  Scores are NaN
    when their values are unknown.
    Note: duplicates need to be handled above this level since ComponentResults is SMILES based

    The logic is as follows:
     1 get the smiles that need to be scored in this call
       this is all inputs except for masked smiles or those in cache
     2 compute the score for the new smiles and add to cache, or create a blank ComponentResults object
     3 update the scores of cached smiles to the SmilesResult object (scores + metadata) for cache hits
     4 add zeros-scores for any unique masked SMILES, e.g. invalid but non-duplicated

     In the case of fragments, we get SMILES from the fragment not the full molecule, but for consistency
     in output writing, caching scores etc

    :param smilies: list of SMILES
    :param scoring_function: the component callable
    :param cache: the cache for the component (will be modified)
    :param filter_mask: array mask to filter out invalid SMILES
    :param index_smiles: list of SMILES to index scores, used when the scored SMILES are fragments
    :returns: the scores
    """
    smilies_to_score, smiles_with_masked_scores, cache_hits = [], [], []
    # to avoid issues with duplicates in smilies we need to explicitly track indices,
    # this can occur for example in LinkInvent when multiple warheads generate the same linker
    smilies_to_score_indices, masked_scores_indices, cache_hits_indices = [], [], []

    use_cache = cache is not None  # some components need the cache to be turned off
    # Scores and cache entries belong to full molecules, even when scoring fragments.
    result_smiles = index_smiles if index_smiles is not None else smilies

    for idx, (filter_flag, smiles) in enumerate(zip(filter_mask, smilies)):
        if filter_flag:
            if use_cache and result_smiles[idx] in cache:
                cache_hits.append(smiles)
                cache_hits_indices.append(idx)
            else:
                smilies_to_score.append(smiles)
                smilies_to_score_indices.append(idx)
        else:
            smiles_with_masked_scores.append(smiles)
            masked_scores_indices.append(idx)

    # Keep the unmasked result for true duplicates. Distinct full molecules sharing
    # a fragment must retain their own masked result.
    smiles_with_masked_scores_filtered = []
    masked_scores_indices_filtered = []
    unmasked_result_smiles = {
        result_smiles[i] for i in smilies_to_score_indices + cache_hits_indices
    }
    for smiles, idx in zip(smiles_with_masked_scores, masked_scores_indices):
        if result_smiles[idx] not in unmasked_result_smiles:
            smiles_with_masked_scores_filtered.append(smiles)
            masked_scores_indices_filtered.append(idx)
    smiles_with_masked_scores = smiles_with_masked_scores_filtered
    masked_scores_indices = masked_scores_indices_filtered

    # handle the case of fragment SMILES, here we will use the full SMILES to keep the score associated with the record
    # while the fragment only for score computation
    if index_smiles is not None:
        index_smiles_to_score = [index_smiles[i] for i in smilies_to_score_indices]
        index_smiles_with_masked_scores = [index_smiles[i] for i in masked_scores_indices]
        cache_hits = [index_smiles[i] for i in cache_hits_indices]
        logger.debug(
            f"Using index smilies for fragment component {type(scoring_function).__name__}"
        )
    else:
        index_smiles_to_score = smilies_to_score
        index_smiles_with_masked_scores = smiles_with_masked_scores

    # debug statement here as invalids are passed in as "None" instead of smiles.
    logger.debug(
        f"Masked smilies for {type(scoring_function).__name__} are {smiles_with_masked_scores}"
    )

    if len(smilies_to_score) > 0:
        _results = scoring_function(smilies_to_score)

        # FIXME: crash and burn because currently we have no way to recover from
        #        this e.g. by setting the scores of missing SMILES to NaN
        if len(_results.scores[0]) != len(smilies_to_score):
            msg = f"Scoring component {scoring_function} has returned {len(_results.scores[0])} but expected {len(smilies_to_score)}"
            logger.critical(msg)
            raise RuntimeError(msg)

        expected_endpoints = getattr(scoring_function, "number_of_endpoints", 1)
        if len(_results.scores) != expected_endpoints:
            msg = (
                f"Scoring component {type(scoring_function).__name__} returned "
                f"{len(_results.scores)} score arrays but declared "
                f"number_of_endpoints={expected_endpoints}. "
                f"Ensure the component returns exactly one score array per endpoint."
            )
            logger.critical(msg)
            raise RuntimeError(msg)

        component_results = SmilesAssociatedComponentResults(
            component_results=_results, smiles=index_smiles_to_score
        )

        if use_cache:
            cache.update((smiles, component_results[smiles]) for smiles in index_smiles_to_score)
    else:
        # in this case, there are no compounds to score. Create blank ComponentResults
        component_results = SmilesAssociatedComponentResults.create_from_scores(
            smiles=[], scores=[[]]
        )

    declared_keys = getattr(scoring_function, "metadata_keys", ())
    if declared_keys:
        component_results._declared_metadata_keys = declared_keys

    if use_cache and len(cache_hits) > 0:  # update the results
        for smiles in cache_hits:
            component_results.data[smiles] = cache[smiles]

    if len(smiles_with_masked_scores) > 0:
        # one score per endpoint
        masked_scores = [(0.0,) * len(smiles_with_masked_scores)] * getattr(
            scoring_function, "number_of_endpoints", 1
        )

        component_results.update_scores(
            smiles=index_smiles_with_masked_scores, scores=masked_scores
        )

    return component_results


def compute_transform(
    component_type,
    params: Tuple,
    smilies: List[str],
    cache: dict,
    valid_mask: np.ndarray[bool],
    index_smiles: Optional[List[str]] = None,
    use_pumas: bool = False,
) -> TransformResults:
    """Compute the component score and transform of it

    :param component_type: type of the component
    :param params: parameters for the component
    :param smilies: list of SMILES
    :param cache: the component's cache
    :param valid_mask: mask for valid SMILES, i.e. false for invalid
    :param index_smiles: list of SMILES to index scores, used when the scored SMILES are fragments
    :returns: dataclass with transformed results
    """

    names, scoring_function, transforms, weights, loss_modulation_flags = params

    component_results = compute_component_scores(
        smilies, scoring_function, cache, valid_mask, index_smiles
    )

    transformed_scores = []
    # this loop is over multiple scores per component
    ## check if any index_smiles are not keys in the component_results.data object:
    if index_smiles is not None:
        missing_scores = [smiles for smiles in index_smiles if smiles not in component_results.data]
    else:
        missing_scores = [smiles for smiles in smilies if smiles not in component_results.data]
    if missing_scores:
        raise RuntimeError(f"Missing scores for {component_type} for {missing_scores}")

    for scores, transform in zip(
        component_results.fetch_scores(
            smiles=index_smiles if index_smiles is not None else smilies, transpose=True
        ),
        transforms,
    ):

        # NOTE: The valid SMILES here are the molecules which are both valid
        #       AND not duplicates i.e. duplicate (and invalid) SMILES in the
        #       BATCH are scored as zero.  This is the same behaviour as in
        #       REINVENT3 and earlier.  The duplicate handling is independent
        #       of the diversity filter (DF) which scores ALL duplicates as
        #       zero i.e. the DF acts globally.
        if use_pumas:
            # PUMAS Transforms operate on float64 so the transformed result may be slightly different to reinvent base scoring.
            if transform:
                transformed = [transform(score) for score in scores]
            else:
                transformed = scores
            transformed_scores.append(transformed * valid_mask)
        else:
            transformed = transform(scores) if transform else scores
            transformed_scores.append(transformed * valid_mask)

    if use_pumas:
        transform_types = [transform.name if transform else None for transform in transforms]
    else:
        transform_types = [transform.params.type if transform else None for transform in transforms]

    # Loss modulation: keep the component's relevance for endpoints that opted in.
    # Relevance is left as-is for valid SMILES and NaN elsewhere so it stays neutral downstream.
    relevance = None
    if any(loss_modulation_flags):
        fetched = component_results.fetch_relevance(
            smiles=index_smiles if index_smiles is not None else smilies, transpose=True
        )

        if fetched is not None:
            relevance = []
            for i, flag in enumerate(loss_modulation_flags):
                if flag and i < len(fetched):
                    arr = np.asarray(fetched[i], dtype=float)
                    relevance.append(np.where(valid_mask, arr, np.nan))
                else:
                    relevance.append(None)

            if all(c is None for c in relevance):
                relevance = None

    transform_result = TransformResults(
        component_type,
        names,
        transform_types,
        transformed_scores,
        component_results,
        weights,
        relevance,
    )

    return transform_result
