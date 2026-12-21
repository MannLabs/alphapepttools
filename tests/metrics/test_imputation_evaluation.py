"""Test metrics for the evaluation of imputation"""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from alphapepttools.metrics import neighborhood_preservation
from alphapepttools.metrics.imputation_evaluation import (
    NEIGHBORHOOD_PRESERVATION_KEY,
    _knn_adjacency,
    _neighborhood_overlap,
)

N_GROUPS = 4
N_REPLICATES = 6
N_NEIGHBORS = N_REPLICATES - 1  # the other replicates of a group


def _brute_force_overlap(before: np.ndarray, after: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Reference implementation: overlap of the k nearest neighbours (excluding self) per observation."""

    def neighbors(embedding: np.ndarray) -> list[set[int]]:
        distances = np.linalg.norm(embedding[:, None, :] - embedding[None, :, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        return [set(np.argsort(row)[:n_neighbors]) for row in distances]

    return np.array(
        [len(a & b) / n_neighbors for a, b in zip(neighbors(before), neighbors(after), strict=True)],
        dtype=float,
    )


@pytest.fixture
def grouped_embedding() -> np.ndarray:
    """Four well-separated groups of six replicates in 2D.

    With `n_neighbors=5`, the nearest neighbours of every observation are exactly the other replicates of
    its group.
    """
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=float)
    return np.repeat(centers, N_REPLICATES, axis=0) + rng.normal(scale=1, size=(N_GROUPS * N_REPLICATES, 2))


@pytest.fixture
def grouped_adata(grouped_embedding) -> ad.AnnData:
    """AnnData object with a 'before' embedding and an 'after' embedding that keeps every neighbourhood."""
    n_obs = grouped_embedding.shape[0]
    rng = np.random.default_rng(1)
    # different dimensionality, scaled and shifted, groups unchanged
    after = np.hstack([3 * grouped_embedding + 7, rng.normal(scale=0.1, size=(n_obs, 1))])
    return ad.AnnData(
        X=np.zeros((n_obs, 3)),
        obs=pd.DataFrame(
            {"group": np.repeat([f"g{i}" for i in range(N_GROUPS)], N_REPLICATES)},
            index=[f"run_{i}" for i in range(n_obs)],
        ),
        obsm={"before": grouped_embedding, "after": after},
    )


class TestKnnAdjacency:
    def test_known_neighbors(self):
        """Neighbours on a 1D line are found correctly and exclude the observation itself."""
        embedding = np.array([[0.0], [1.0], [2.5], [10.0], [11.0], [12.5]])

        adjacency = _knn_adjacency(embedding, n_neighbors=2).toarray()

        expected = np.zeros((6, 6), dtype=bool)
        for row, neighbors in enumerate([(1, 2), (0, 2), (0, 1), (4, 5), (3, 5), (3, 4)]):
            expected[row, list(neighbors)] = True
        np.testing.assert_array_equal(adjacency, expected)

    @pytest.mark.parametrize("n_neighbors", [1, 3, 5])
    def test_shape_and_row_sums(self, grouped_embedding, n_neighbors: int):
        """Every row has exactly `n_neighbors` neighbours and no self-loop."""
        adjacency = _knn_adjacency(grouped_embedding, n_neighbors=n_neighbors)

        n_obs = grouped_embedding.shape[0]
        assert adjacency.shape == (n_obs, n_obs)
        np.testing.assert_array_equal(np.asarray(adjacency.sum(axis=1)).ravel(), n_neighbors)
        assert not adjacency.diagonal().any()

    def test_duplicate_observations_exclude_self(self):
        """Identical observations must not be counted as their own neighbour."""
        embedding = np.zeros((5, 2))

        adjacency = _knn_adjacency(embedding, n_neighbors=2)

        assert not adjacency.diagonal().any()
        np.testing.assert_array_equal(np.asarray(adjacency.sum(axis=1)).ravel(), 2)


class TestNeighborhoodOverlap:
    def test_identical_embeddings(self, grouped_embedding):
        """Identical embeddings preserve every neighbourhood."""
        result = _neighborhood_overlap(grouped_embedding, grouped_embedding, n_neighbors=5)

        np.testing.assert_array_equal(result["per_observation"], 1)
        assert result["mean_overlap"] == pytest.approx(1)
        assert result["adjusted_overlap"] == pytest.approx(1)

    def test_chance_overlap(self, grouped_embedding):
        """The chance level is n_neighbors / (n_obs - 1)."""
        n_obs = grouped_embedding.shape[0]

        result = _neighborhood_overlap(grouped_embedding, grouped_embedding, n_neighbors=5)

        assert result["chance_overlap"] == pytest.approx(5 / (n_obs - 1))

    @pytest.mark.parametrize("n_neighbors", [1, 3, 7])
    def test_matches_brute_force(self, n_neighbors: int):
        """Overlap per observation and its summaries match a brute-force reference implementation."""
        rng = np.random.default_rng(42)
        before = rng.normal(size=(30, 4))
        after = before + rng.normal(scale=0.5, size=before.shape)

        result = _neighborhood_overlap(before, after, n_neighbors=n_neighbors)

        expected = _brute_force_overlap(before, after, n_neighbors)
        chance = n_neighbors / (before.shape[0] - 1)
        np.testing.assert_allclose(result["per_observation"], expected)
        assert result["mean_overlap"] == pytest.approx(expected.mean())
        assert result["adjusted_overlap"] == pytest.approx((expected.mean() - chance) / (1 - chance))

    def test_values_in_range(self):
        """Overlap per observation is a fraction between 0 and 1."""
        rng = np.random.default_rng(3)

        result = _neighborhood_overlap(rng.normal(size=(40, 3)), rng.normal(size=(40, 3)), n_neighbors=5)

        assert (result["per_observation"] >= 0).all()
        assert (result["per_observation"] <= 1).all()

    def test_unrelated_embeddings_near_chance(self):
        """Two unrelated random embeddings give an adjusted overlap close to 0."""
        rng = np.random.default_rng(7)
        adjusted = [
            _neighborhood_overlap(rng.normal(size=(200, 3)), rng.normal(size=(200, 3)), n_neighbors=5)[
                "adjusted_overlap"
            ]
            for _ in range(20)
        ]

        assert np.mean(adjusted) == pytest.approx(0, abs=0.05)

    def test_all_neighbors_gives_nan(self, grouped_embedding):
        """With n_neighbors = n_obs - 1 every observation neighbours all others; the correction is undefined."""
        n_obs = grouped_embedding.shape[0]
        rng = np.random.default_rng(5)

        result = _neighborhood_overlap(grouped_embedding, rng.normal(size=(n_obs, 2)), n_neighbors=n_obs - 1)

        assert result["mean_overlap"] == pytest.approx(1)
        assert result["chance_overlap"] == pytest.approx(1)
        assert np.isnan(result["adjusted_overlap"])

    def test_mixed_groups_lower_overlap(self, grouped_embedding):
        """Moving replicates into other groups lowers the overlap of the affected observations."""
        after = grouped_embedding.copy()
        # swap one replicate of group 0 with one replicate of group 1
        after[[0, N_REPLICATES]] = after[[N_REPLICATES, 0]]

        result = _neighborhood_overlap(grouped_embedding, after, n_neighbors=5)

        assert result["per_observation"][0] == pytest.approx(0)  # all its neighbours are now from group 1
        assert result["per_observation"][N_REPLICATES] == pytest.approx(0)
        # untouched groups keep their neighbourhoods
        np.testing.assert_array_equal(result["per_observation"][2 * N_REPLICATES :], 1)
        assert result["adjusted_overlap"] < 1


class TestNeighborhoodPreservation:
    def test_inplace_stores_results(self, grouped_adata):
        """With inplace=True, per-observation overlaps go to obs and the summary to uns."""
        result = neighborhood_preservation(grouped_adata, before="before", after="after", n_neighbors=N_NEIGHBORS)

        assert result is None
        key = "before_vs_after"
        np.testing.assert_array_equal(grouped_adata.obs[f"{key}_overlap"].to_numpy(), 1)

        summary = grouped_adata.uns["metrics"][NEIGHBORHOOD_PRESERVATION_KEY][key]
        assert set(summary) == {"mean_overlap", "chance_overlap", "adjusted_overlap", "n_neighbors"}
        assert summary["adjusted_overlap"] == pytest.approx(1)
        assert summary["chance_overlap"] == pytest.approx(N_NEIGHBORS / (grouped_adata.n_obs - 1))
        assert summary["n_neighbors"] == N_NEIGHBORS

    def test_key_added(self, grouped_adata):
        """A custom `key_added` is used for the obs column and the uns entry."""
        neighborhood_preservation(grouped_adata, before="before", after="after", key_added="knn")

        assert "knn_overlap" in grouped_adata.obs
        assert "knn" in grouped_adata.uns["metrics"][NEIGHBORHOOD_PRESERVATION_KEY]

    def test_multiple_comparisons_are_kept(self, grouped_adata):
        """Results of several comparisons are stored side by side."""
        neighborhood_preservation(grouped_adata, before="before", after="after", key_added="first")
        neighborhood_preservation(grouped_adata, before="after", after="before", key_added="second")

        assert set(grouped_adata.uns["metrics"][NEIGHBORHOOD_PRESERVATION_KEY]) == {"first", "second"}

    def test_not_inplace_returns_dict_and_keeps_adata(self, grouped_adata):
        """With inplace=False, the results are returned and adata is not modified."""
        obs_before = grouped_adata.obs.copy()

        result = neighborhood_preservation(grouped_adata, before="before", after="after", inplace=False)

        assert set(result) == {"per_observation", "mean_overlap", "chance_overlap", "adjusted_overlap"}
        assert result["per_observation"].shape == (grouped_adata.n_obs,)
        assert result["adjusted_overlap"] == pytest.approx(1)
        pd.testing.assert_frame_equal(grouped_adata.obs, obs_before)
        assert "metrics" not in grouped_adata.uns

    @pytest.mark.parametrize(("before", "after"), [("missing", "after"), ("before", "missing")])
    def test_missing_embedding_raises(self, grouped_adata, before: str, after: str):
        """A key that is not in obsm raises a KeyError."""
        with pytest.raises(KeyError, match="missing"):
            neighborhood_preservation(grouped_adata, before=before, after=after)

    @pytest.mark.parametrize("n_neighbors", [0, -1, N_GROUPS * N_REPLICATES])
    def test_invalid_n_neighbors_raises(self, grouped_adata, n_neighbors: int):
        """n_neighbors outside 1 ... n_obs - 1 raises a ValueError."""
        with pytest.raises(ValueError, match="n_neighbors"):
            neighborhood_preservation(grouped_adata, before="before", after="after", n_neighbors=n_neighbors)
