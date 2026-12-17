from __future__ import annotations

import numpy as np

from ..diversity_filter import DiversityFilter


class PenalizeSameSmiles(DiversityFilter):
    """Penalize previously generated compounds."""

    def _select_active(
        self,
        scores: np.ndarray,
        smilies: list[str],
        mask: np.ndarray,
    ) -> list[int]:
        """Process all valid SMILES, including previously seen ones."""
        return np.flatnonzero(mask).tolist()

    def calculate_penalty(
        self, scores: np.ndarray, smilies: list[str]
    ) -> tuple[np.ndarray, None | list[tuple[list[int], int]]]:
        penalties = np.ones_like(scores)
        for i, smiles in enumerate(smilies):
            if smiles in self.smiles_memory and self.penalty_multiplier is not None:
                penalties[i] = self.penalty_multiplier

            self.smiles_memory.add(smiles)

        return penalties, None

    def peek_penalty(self, scores: np.ndarray, smilies: list[str]) -> np.ndarray:
        """Return penalties without modifying the SMILES memory.

        :param scores: scores array — used only for shape and dtype
        :param smilies: SMILES strings to query
        :returns: penalty multipliers, one per entry in *smilies*
        """
        penalties = np.ones_like(scores)
        if self.penalty_multiplier is not None:
            for i, smiles in enumerate(smilies):
                if smiles in self.smiles_memory:
                    penalties[i] = self.penalty_multiplier

        return penalties

    def count_full_buckets(self) -> int:
        return 0

    def count_total_buckets(self) -> int:
        return 0
