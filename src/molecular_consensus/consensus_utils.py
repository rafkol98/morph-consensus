"""
Shared utilities for HEST morphological-consensus experiments.

This module contains reusable configuration, data I/O, spatial matching,
RNA-similarity and statistical helpers.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import binomtest, wilcoxon


# -----------------------------------------------------------------------------
# Project config
# -----------------------------------------------------------------------------
HEST = Path("/well/rittscher/users/mju725/hest_atlas/data/HEST1K")
ROOT = Path(
    "/well/rittscher/users/mju725/hest_atlas/"
    "experiments_consensus/encoder_agreement_gpu"
)
ANALYSIS_ROOT = Path(__file__).resolve().parents[2] / "outputs"
CACHE_ROOT = ANALYSIS_ROOT / "cache"
RESULTS_ROOT = ANALYSIS_ROOT / "tables"
TECHNOLOGIES = ("Visium", "Xenium")

ENCODERS = [
    "uni_v2", "phikon_v2", "conch_v1", "virchow2",
    "genbio-pathfm", "conch_v15", "gigapath", "hoptimus1",
]

encoders = ENCODERS

RNA_SPACES = {
    "pca": "rna_cosine_pca",
    "full": "rna_cosine_full",
}

MIN_PAIRS = 20
N_BINS = 5


# -----------------------------------------------------------------------------
# Metadata, sample selection, and aligned patch/RNA loading
# -----------------------------------------------------------------------------
def load_metadata(hest_dir: Path = HEST) -> pd.DataFrame:
    """Read HEST metadata from per-sample JSON files or a HEST CSV."""
    hest_dir = Path(hest_dir)
    meta_files = sorted((hest_dir / "metadata").glob("*.json"))

    if meta_files:
        meta = pd.DataFrame([json.loads(p.read_text()) for p in meta_files])
    else:
        csvs = sorted(
            list(hest_dir.glob("HEST_v*.csv"))
            + list((hest_dir / "metadata").glob("HEST_v*.csv"))
        )
        if not csvs:
            raise FileNotFoundError(
                f"No HEST metadata in {hest_dir}/metadata or HEST_v*.csv"
            )
        meta = pd.read_csv(csvs[-1])

    meta["id"] = meta["id"].astype(str)
    return meta.drop_duplicates("id").copy()


@lru_cache(maxsize=None)
def get_completed_samples(k: int) -> set[str]:
    """Return sample IDs with success markers and a pairs_k{k} file.

    Call ``get_completed_samples.cache_clear()`` after generating new samples.
    """
    return {
        p.parent.name
        for p in ROOT.glob("*/_SUCCESS.json")
        if (p.parent / f"pairs_k{k}.parquet").exists()
    }


def get_chosen_samples(
    meta: pd.DataFrame,
    organ: str | None = None,
    technology: str | None = None,
    species: str | None = None,
    k: int = 20,
) -> pd.DataFrame:
    """Filter metadata by requested categories and completed analysis files."""
    chosen = meta

    for col, value in [
        ("organ", organ),
        ("st_technology", technology),
        ("species", species),
    ]:
        if value is not None:
            chosen = chosen[
                chosen[col].astype(str).str.casefold() == str(value).casefold()
            ]

    chosen = chosen[chosen["id"].isin(get_completed_samples(k))].copy()
    print(f"Selected: {len(chosen):,} completed samples (k={k})")

    if chosen.empty:
        raise ValueError("No completed samples match these filters")
    return chosen


def get_aligned_barcodes(sample: str) -> pd.Index:
    """Read barcodes in the exact local-row order used by pair indices."""
    barcodes = pd.read_parquet(
        ROOT / str(sample) / "aligned_patches.parquet",
        columns=["barcode"],
    )["barcode"].astype(str)

    if barcodes.duplicated().any():
        raise ValueError(f"{sample}: duplicate barcodes in aligned patches")
    return pd.Index(barcodes)


def load_aligned_rna(sample: str):
    """Return RNA aligned to the saved pair indices (requires anndata)."""
    import anndata as ad

    barcodes = get_aligned_barcodes(sample)
    rna = ad.read_h5ad(HEST / "st" / f"{sample}.h5ad")

    if not rna.obs_names.is_unique:
        raise ValueError(f"{sample}: duplicate RNA barcodes")
    if not barcodes.isin(rna.obs_names).all():
        raise ValueError(f"{sample}: missing RNA rows")

    aligned = rna[barcodes.tolist()].copy()
    if not aligned.obs_names.equals(barcodes):
        raise RuntimeError(f"{sample}: failed to align RNA to pair indices")
    return aligned


# -----------------------------------------------------------------------------
# Spatial distance tolerances and generic low/high consensus matching
# -----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def get_q2_max_gap(sample: str) -> float:
    """Quarter of the median nearest-spot spacing in native spatial units.

    Reads spatial coordinates directly from the H5AD file.
    """
    with h5py.File(HEST / "st" / f"{sample}.h5ad", "r") as f:
        if "obsm/spatial" not in f:
            raise KeyError("spatial")
        xy = np.asarray(f["obsm/spatial"][:, :2])

    xy = np.unique(xy[np.isfinite(xy).all(axis=1)], axis=0)
    if len(xy) < 2:
        raise ValueError(f"{sample}: insufficient spatial coordinates")

    nearest = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return 0.25 * float(np.median(nearest))


def match_consensus_pairs(pairs: pd.DataFrame, max_gap: float) -> pd.DataFrame:
    """Match low (1–2) and high (6–8) vote candidates within the same query.

    For each high-vote candidate, find the nearest low-vote candidate in spatial
    distance, retain pairs with an absolute distance gap <= max_gap, then keep
    the smallest-gap pair per query.
    """
    if not np.isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be finite and non-negative")

    pairs = pairs.loc[
        np.isfinite(pairs["spatial_distance"])
        & pairs["spatial_distance"].ge(0)
        & pairs["query"].ne(pairs["candidate"])
        & pairs["agreement"].between(1, 8)
    ].copy()

    groups = {"low": (1, 2), "high": (6, 8)}
    sides = {}

    for group, limits in groups.items():
        side = pairs.loc[pairs["agreement"].between(*limits)].copy()
        side = side.rename(
            columns={c: f"{c}_{group}" for c in side if c != "query"}
        )
        sides[group] = side.sort_values(
            [f"spatial_distance_{group}", "query", f"candidate_{group}"]
        )

    if any(side.empty for side in sides.values()):
        return pd.DataFrame()

    matched = pd.merge_asof(
        sides["high"],
        sides["low"],
        by="query",
        left_on="spatial_distance_high",
        right_on="spatial_distance_low",
        direction="nearest",
    )

    matched = matched.dropna(subset=["candidate_low"]).copy()
    matched["distance_span"] = (
        matched["spatial_distance_high"] - matched["spatial_distance_low"]
    ).abs()

    matched = (
        matched.loc[matched["distance_span"] <= max_gap]
        .sort_values([
            "distance_span", "query", "candidate_high", "candidate_low"
        ])
        .drop_duplicates("query")
        .sort_values("query")
        .reset_index(drop=True)
    )

    for group in groups:
        matched[f"candidate_{group}"] = (
            matched[f"candidate_{group}"].astype("int64")
        )
    return matched


# -----------------------------------------------------------------------------
# RNA expression reconstruction and pairwise similarity
# -----------------------------------------------------------------------------

def get_q2_gene_matrix(sample: str, rna):
    """Reconstruct log-normalised expression and load the PCA gene mask.

    Gene-centred cosine uses all retained genes. The Boolean mask identifies
    the highly variable genes used for PCA.
    """
    folder = ROOT / str(sample)
    genes = pd.read_parquet(
        folder / "rna_genes.parquet", columns=["gene", "pca_hvg"]
    )
    with (folder / "metadata.json").open() as f:
        settings = json.load(f)

    source = settings["rna_count_source"]
    counts = rna.X if source == "X" else rna.layers[source]

    if rna.var_names.is_unique:
        positions = rna.var_names.get_indexer(genes["gene"])
    else:
        # Use the detection filter to identify retained genes with duplicate names.
        detected = np.asarray((counts > 0).sum(axis=0)).ravel()
        positions = np.flatnonzero(
            detected >= settings["gene_filter_min_cells"]
        )

    if (positions < 0).any() or not np.array_equal(
        rna.var_names[positions], genes["gene"]
    ):
        raise ValueError(
            f"{sample}: retained genes differ from the original atlas"
        )
    if not genes["pca_hvg"].any():
        raise ValueError(f"{sample}: empty PCA gene list")

    counts = sparse.csr_matrix(counts[:, positions], dtype=np.float64)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    scale = np.divide(
        1e4, totals, out=np.zeros_like(totals), where=totals > 0
    )
    x = counts.multiply(scale[:, None]).tocsr()
    np.log1p(x.data, out=x.data)
    return x, genes["pca_hvg"].to_numpy(dtype=bool)


def pca_gene_cosines(
    x, query: np.ndarray, candidate: np.ndarray, batch_size: int = 2048
) -> np.ndarray:
    """Compute uncentred and *gene-centred* full-expression cosines on GPU.

    The two columns contain uncentred and gene-centred similarities,
    respectively. Requires CuPy with CUDA.
    """
    import cupy as cp
    import cupyx.scipy.sparse as cpx_sparse

    x = cpx_sparse.csr_matrix(x)

    mean = cp.asarray(x.mean(axis=0)).ravel()
    dot_mean = cp.asarray(x @ mean).ravel()
    mean_sq = mean @ mean

    norm_sq = cp.asarray(x.multiply(x).sum(axis=1)).ravel()
    centred_sq = norm_sq - 2 * dot_mean + mean_sq
    tolerance = 32 * cp.finfo(x.dtype).eps * (
        norm_sq + 2 * cp.abs(dot_mean) + mean_sq
    )

    norms = cp.sqrt(norm_sq)
    centred_norms = cp.sqrt(
        cp.where(centred_sq > tolerance, centred_sq, 0.0)
    )

    query = cp.asarray(query, dtype=cp.int32)
    candidate = cp.asarray(candidate, dtype=cp.int32)
    scores = cp.full((len(query), 2), cp.nan, dtype=cp.float64)

    for start in range(0, len(query), batch_size):
        batch = slice(start, start + batch_size)
        q, c = query[batch], candidate[batch]

        dot = cp.asarray(x[q].multiply(x[c]).sum(axis=1)).ravel()
        denominator = norms[q] * norms[c]
        scores[batch, 0] = cp.where(
            denominator > 0,
            dot / cp.where(denominator > 0, denominator, 1),
            cp.nan,
        )

        centred_dot = dot - dot_mean[q] - dot_mean[c] + mean_sq
        denominator = centred_norms[q] * centred_norms[c]
        scores[batch, 1] = cp.where(
            denominator > 0,
            centred_dot / cp.where(denominator > 0, denominator, 1),
            cp.nan,
        )

    return cp.asnumpy(scores)


def read_q2_pairs(
    sample: str,
    k: int = 20,
    rna_col: str = "rna_cosine_pca",
    rna=None,
    extra_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Load pair data plus any requested encoder ranks, votes or similarities.

    The returned ``rna_cosine_full`` scores are gene-centred. The Parquet
    column is uncentred. Computing missing centred scores requires CuPy.
    """
    if rna_col not in RNA_SPACES.values():
        raise ValueError(f"Unknown RNA metric: {rna_col}")

    path = ROOT / str(sample) / f"pairs_k{k}.parquet"
    base = ["query", "candidate", "agreement", "spatial_distance"]
    columns = list(dict.fromkeys(base + list(extra_columns)))

    if rna_col != "rna_cosine_full":
        return pd.read_parquet(path, columns=list(dict.fromkeys(columns + [rna_col])))

    # Do not use rna_cosine_full directly from the parquet: it is uncentred.
    columns = [col for col in columns if col != "rna_cosine_full"]
    pairs = pd.read_parquet(path, columns=columns)
    folder = CACHE_ROOT / "rna_full_centred"
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / f"{sample}_k{k}.npy"

    if cache.exists():
        scores = np.load(cache)
    else:
        if rna is None:
            rna = load_aligned_rna(sample)
        x, _ = get_q2_gene_matrix(sample, rna)
        scores = pca_gene_cosines(
            x,
            pairs["query"].to_numpy(dtype=int),
            pairs["candidate"].to_numpy(dtype=int),
        )[:, 1]
        np.save(cache, scores)

    if len(scores) != len(pairs):
        raise ValueError(f"{sample}: cached RNA scores do not match pairs")

    pairs[rna_col] = scores
    return pairs


def get_consensus_rna(
    sample: str,
    k: int = 20,
    rna_col: str = "rna_cosine_pca",
):
    """Return spatially matched low/high candidates and aligned RNA."""
    rna = load_aligned_rna(sample)
    max_gap = get_q2_max_gap(sample)
    pairs = read_q2_pairs(sample, k, rna_col, rna=rna)
    matched = match_consensus_pairs(pairs, max_gap)

    if not matched.empty:
        indices = matched[
            ["query", "candidate_low", "candidate_high"]
        ].to_numpy()
        if (
            not np.isfinite(indices).all()
            or (indices != np.floor(indices)).any()
            or (indices < 0).any()
            or (indices >= rna.n_obs).any()
        ):
            raise ValueError(f"{sample}: invalid patch indices")

    matched.attrs["max_gap"] = max_gap
    return matched, rna


# -----------------------------------------------------------------------------
# Reusable statistical tests and summaries
# -----------------------------------------------------------------------------

def positive_sign_test(effects: pd.Series | np.ndarray) -> float:
    """One-sided sign test on nonzero effects (positive > negative)."""
    effects = np.asarray(effects, dtype=float)
    effects = effects[np.isfinite(effects)]
    nonzero = effects[~np.isclose(effects, 0, rtol=0, atol=1e-12)]
    if len(nonzero) == 0:
        return 1.0
    return binomtest(
        int((nonzero > 0).sum()), len(nonzero),
        p=0.5, alternative="greater",
    ).pvalue


def calculate_stats(
    unadjusted: pd.DataFrame,
    adjusted: pd.DataFrame,
    k: int,
) -> pd.DataFrame:
    """Summarise two sample-level contrasts with sign and Wilcoxon tests."""
    comparison = adjusted.merge(
        unadjusted, on="sample", how="inner", validate="one_to_one"
    ).dropna(subset=["unadjusted", "adjusted"])

    if len(comparison) < 10:
        return pd.DataFrame()

    rows = []
    for mode in ["unadjusted", "adjusted"]:
        x = comparison[mode].to_numpy()
        nonzero = x[x != 0]
        rows.append({
            "k": k,
            "mode": mode,
            "n_samples": len(x),
            "mean_difference": x.mean(),
            "median_difference": np.median(x),
            "positive_pct": 100 * (x > 0).mean(),
            "wilcoxon_p": (
                wilcoxon(x, alternative="greater").pvalue
                if len(nonzero) else np.nan
            ),
            "sign_p": (
                binomtest(
                    (nonzero > 0).sum(), len(nonzero), alternative="greater"
                ).pvalue if len(nonzero) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def calculate_stats_by_category(
    unadjusted: pd.DataFrame,
    adjusted: pd.DataFrame,
    meta: pd.DataFrame,
    category: str,
    k: int,
) -> pd.DataFrame:
    """Summarise sample-level effects within each metadata category."""
    rows = []
    for value, group in meta.dropna(subset=[category]).groupby(category):
        ids = group["id"]
        u = unadjusted[unadjusted["sample"].isin(ids)]
        a = adjusted[adjusted["sample"].isin(ids)]
        stats = calculate_stats(u, a, k)
        if stats.empty:
            continue
        stats["category"] = category
        stats["category_value"] = value
        rows.append(stats)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


__all__ = [
    "HEST", "ROOT", "RESULTS_ROOT", "CACHE_ROOT", "ENCODERS", "encoders",
    "RNA_SPACES", "MIN_PAIRS", "N_BINS",
    "load_metadata", "get_completed_samples", "get_chosen_samples",
    "get_aligned_barcodes", "load_aligned_rna", "get_q2_max_gap",
    "match_consensus_pairs", "get_q2_gene_matrix", "pca_gene_cosines",
    "read_q2_pairs", "get_consensus_rna", "positive_sign_test",
    "calculate_stats", "calculate_stats_by_category",
]
