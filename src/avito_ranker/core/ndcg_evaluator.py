import numpy as np
from numpy.typing import NDArray


class NdcgEvaluator:
    """Computes mean NDCG@k over search_id groups with at least one positive target."""

    def __init__(self, k: int = 10) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self._k = k

    def evaluate(
        self,
        search_ids: NDArray[np.str_],
        item_ids: NDArray[np.str_],
        targets: NDArray[np.float64],
        scores: NDArray[np.float64],
    ) -> float:
        """Return mean NDCG@k across queries where max(target) > 0."""
        if not (len(search_ids) == len(item_ids) == len(targets) == len(scores)):
            raise ValueError("All input arrays must have the same length.")

        order = np.lexsort((item_ids, -scores, search_ids))
        s_ids = search_ids[order]
        y_sorted = targets[order]

        _, group_starts, group_counts = np.unique(
            s_ids, return_index=True, return_counts=True
        )
        # np.unique returns sorted unique values; order already grouped by search_ids
        ndcg_scores: list[float] = []
        discounts = 1.0 / np.log2(np.arange(2, self._k + 2, dtype=np.float64))

        for start, count in zip(group_starts, group_counts, strict=True):
            y_group = y_sorted[start : start + count]
            if y_group.max() <= 0.0:
                continue

            top_k = min(count, self._k)
            dcg = float(np.sum(y_group[:top_k] * discounts[:top_k]))

            ideal_y = np.sort(y_group)[::-1][:top_k]
            idcg = float(np.sum(ideal_y * discounts[:top_k]))
            ndcg_scores.append(dcg / idcg if idcg > 0.0 else 0.0)

        if not ndcg_scores:
            return 0.0
        return float(np.mean(ndcg_scores))
