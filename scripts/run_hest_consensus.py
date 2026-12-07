#!/usr/bin/env python3
"""GPU HEST-Embed consensus atlas: top-k=10,20,50, one sample at a time.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from itertools import combinations
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import scanpy as sc
import torch
import torch.nn.functional as F
import cupy as cp
import cupyx.scipy.sparse as cpxs
import rapids_singlecell as rsc
from tqdm.auto import tqdm

ENCODERS = [
    "uni_v2", "phikon_v2", "conch_v1", "virchow2",
    "genbio-pathfm", "conch_v15", "gigapath", "hoptimus1",
]
KS = (10, 20, 50)
LOG = logging.getLogger("hest_consensus")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path,
                   default=Path("/well/rittscher/users/mju725/hest_atlas/merged_embeddings"))
    p.add_argument("--hest-dir", type=Path,
                   default=Path("/well/rittscher/users/mju725/hest_atlas/data/HEST1K"))
    p.add_argument("--output-dir", type=Path,
                   default=Path("/well/rittscher/users/mju725/hest_atlas/experiments_consensus/encoder_agreement_gpu"))
    p.add_argument("--samples", nargs="*", default=None, help="Optional explicit sample IDs")
    p.add_argument("--limit", type=int, default=None, help="First N samples for a smoke test")
    p.add_argument("--batch-size", type=int, default=1024, help="Chunk size for exact neighbour search")
    p.add_argument("--pair-batch-size", type=int, default=2048)
    p.add_argument("--min-cells-per-gene", type=int, default=3)
    p.add_argument("--hvg", type=int, default=2000)
    p.add_argument("--n-pcs", type=int, default=50)
    p.add_argument("--counts-layer", default=None,
                   help="Use counts from this RNA layer instead of .X")
    p.add_argument("--overwrite", action="store_true", help="Rebuild completed samples")
    p.add_argument("--strict", action="store_true", help="Stop instead of logging and skipping failures")
    return p.parse_args()


def json_dump(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))


def valid_output(folder):
    marker = folder / "_SUCCESS.json"
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text())
        return all((folder / f).is_file() and (folder / f).stat().st_size > 0
                   for f in meta["files"])
    except (OSError, ValueError, KeyError):
        return False


def load_atlas(cache_dir):
    embeddings = {}
    patches = None
    for enc in ENCODERS:
        path = cache_dir / f"{enc}.npy"
        table_path = cache_dir / f"{enc}_patches.parquet"
        X = np.load(path, mmap_mode="r")
        t = pd.read_parquet(table_path, columns=["sample_id", "patch_index", "barcode"])
        if X.ndim != 2 or len(X) != len(t):
            raise ValueError(f"Embedding/table length mismatch for {enc}")
        if patches is None:
            patches = t
        elif not patches.equals(t):
            raise ValueError(f"Patch order/identities differ for {enc}")
        embeddings[enc] = X
    by_sample = patches.groupby("sample_id", sort=False).indices
    return embeddings, patches, by_sample


def load_sample(sample, embeddings, patches, rows_by_sample, hest_dir, counts_layer):
    rows = rows_by_sample[sample]
    table = patches.iloc[rows].reset_index(drop=True).copy()
    barcodes = table["barcode"].astype(str).to_numpy()
    if not pd.Index(barcodes).is_unique:
        raise ValueError(f"{sample}: duplicate barcodes in embedding table")
    rna = ad.read_h5ad(hest_dir / "st" / f"{sample}.h5ad")
    if not rna.obs_names.is_unique:
        raise ValueError(f"{sample}: non-unique RNA barcodes")
    if not pd.Index(barcodes).isin(rna.obs_names).all():
        raise ValueError(f"{sample}: missing RNA barcodes")
    rna = rna[barcodes].copy()
    if counts_layer is not None:
        if counts_layer not in rna.layers:
            raise ValueError(f"{sample}: RNA layer {counts_layer!r} not found")
        rna.X = rna.layers[counts_layer].copy()
    sums = np.asarray(rna.X.sum(axis=1)).ravel()
    keep = np.isfinite(sums) & (sums > 0)
    if not np.all(keep):
        rna = rna[keep].copy()
        table = table.loc[keep].reset_index(drop=True)
        rows = rows[keep]
    table.insert(0, "local_row", np.arange(len(table), dtype=np.int32))
    table.insert(1, "atlas_row", np.asarray(rows, dtype=np.int64))
    if "spatial" in rna.obsm:
        spatial = np.asarray(rna.obsm["spatial"])
        if spatial.ndim == 2 and spatial.shape[1] >= 2:
            table["spatial_x"] = spatial[:, 0].astype(np.float32)
            table["spatial_y"] = spatial[:, 1].astype(np.float32)
    Es = {enc: embeddings[enc][rows] for enc in ENCODERS}
    if not rna.obs_names.equals(pd.Index(table["barcode"].astype(str))):
        raise RuntimeError(f"{sample}: failed to preserve barcode alignment")
    return Es, rna, table


@torch.inference_mode()
def exact_knn(X, k, batch_size=1024):
    """GPU exact cosine top-k search, sorted; query excluded."""
    n = len(X)
    if n <= k:
        raise ValueError(f"Only {n} patches, need >{k}")
    device = torch.device("cuda")
    E = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=device)
    E = F.normalize(E, dim=1)
    out = np.empty((n, k), dtype=np.int32)
    for st in range(0, n, batch_size):
        en = min(st + batch_size, n)
        sims = E[st:en] @ E.T
        sims[torch.arange(en - st, device=device), torch.arange(st, en, device=device)] = -torch.inf
        out[st:en] = torch.topk(sims, k=k, dim=1, sorted=True).indices.cpu().numpy()
    del E
    return out


@torch.inference_mode()
def build_directed_pairs(neighbours, names):
    """Return sorted unique directed query/candidate pairs and 1-based ranks per encoder.

    ranks == 0 denotes absent from encoder's top-50. Pair construction uses GPU.
    """
    n, k = neighbours[names[0]].shape
    ne = len(names)
    N = torch.stack([torch.as_tensor(neighbours[e], device="cuda", dtype=torch.int64)
                     for e in names], dim=1)  # (n, encoders, k)
    ids = (torch.arange(n, device="cuda")[:, None, None] * n + N).reshape(-1)
    unique_ids, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    encoded = torch.arange(ne, device="cuda", dtype=torch.int64)[None, :, None].expand(n, ne, k).reshape(-1)
    rank = torch.arange(1, k + 1, device="cuda", dtype=torch.uint8)[None, None, :].expand(n, ne, k).reshape(-1)
    ranks = torch.zeros((len(unique_ids), ne), device="cuda", dtype=torch.uint8)
    ranks[inverse, encoded] = rank
    q = (unique_ids // n).cpu().numpy().astype(np.int32)
    c = (unique_ids % n).cpu().numpy().astype(np.int32)
    r = ranks.cpu().numpy()
    del N, ids, unique_ids, inverse, encoded, rank, ranks
    return q, c, r


@torch.inference_mode()
def gpu_encoder_cosines(Es, q, c, batch_size):
    """Compute all individual encoder cosines once for the top-50 union."""
    m = len(q)
    ans = {}
    q_gpu = torch.as_tensor(q.astype(np.int64), device="cuda")
    c_gpu = torch.as_tensor(c.astype(np.int64), device="cuda")
    for enc, emb in Es.items():
        E = F.normalize(torch.as_tensor(np.ascontiguousarray(emb, dtype=np.float32), device="cuda"), dim=1)
        out = np.empty(m, dtype=np.float32)
        chunk = max(128, min(batch_size, max(128, 2_000_000 // E.shape[1])))
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            out[start:end] = (E[q_gpu[start:end]] * E[c_gpu[start:end]]).sum(dim=1).cpu().numpy()
        ans[enc] = out
        del E
    del q_gpu, c_gpu
    return ans


def raw_counts_ok(X):
    vals = X.data if sparse.issparse(X) else np.asarray(X)
    return (np.isfinite(vals).all() and (vals >= 0).all()
            and np.allclose(vals, np.rint(vals), atol=1e-5, rtol=0))


def rna_preprocess_and_similarities(rna, q, c, n_pcs, hvg, min_cells_per_gene, batch_size):
    """One GPU RNA normalisation/log1p/PCA, full+PCA cosine for top-50 pair union.

    Full-expression cosine uses all genes observed in >=min_cells_per_gene spots.
    PCA uses HVGs if there are >hvg genes, otherwise all genes.
    """
    if not raw_counts_ok(rna.X):
        raise ValueError("Expected RAW RNA counts in .X (or --counts-layer), not log-normalised expression")
    a = rna.copy()
    sc.pp.filter_genes(a, min_cells=min_cells_per_gene)
    if a.n_vars < 3 or a.n_obs < 3:
        raise ValueError("Not enough spots/genes after RNA filtering")
    a.X = a.X.astype(np.float32)
    rsc.get.anndata_to_GPU(a)
    rsc.pp.normalize_total(a, target_sum=1e4)
    rsc.pp.log1p(a)

    m = len(q)
    full_sim = np.empty(m, dtype=np.float32)
    Q = cp.asarray(q)
    C = cp.asarray(c)
    X = a.X
    is_sparse = cpxs.issparse(X)
    if is_sparse:
        X = X.tocsr()
        norms = cp.sqrt(cp.asarray(X.multiply(X).sum(axis=1)).ravel())
    else:
        X = cp.asarray(X)
        norms = cp.linalg.norm(X, axis=1)
    for st in range(0, m, batch_size):
        en = min(st + batch_size, m)
        qi, ci = Q[st:en], C[st:en]
        if is_sparse:
            dot = cp.asarray(X[qi].multiply(X[ci]).sum(axis=1)).ravel()
        else:
            dot = cp.sum(X[qi] * X[ci], axis=1)
        full_sim[st:en] = cp.asnumpy(dot / cp.maximum(norms[qi] * norms[ci], 1e-12))
    del X, norms

    # Select highly variable genes for PCA only.
    if a.n_vars > hvg:
        rsc.pp.highly_variable_genes(a, n_top_genes=hvg, flavor="seurat")
        hvgs = np.asarray(a.var["highly_variable"], dtype=bool)
    else:
        hvgs = np.ones(a.n_vars, dtype=bool)
    pca_input = a[:, hvgs].copy() if not hvgs.all() else a
    dims = min(n_pcs, pca_input.n_obs - 1, pca_input.n_vars - 1)
    if dims < 1:
        raise ValueError("Insufficient rank for PCA")
    rsc.pp.pca(pca_input, n_comps=dims, random_state=42)
    P = cp.asarray(pca_input.obsm["X_pca"], dtype=cp.float32)
    pca_cpu = cp.asnumpy(P).astype(np.float32, copy=False)
    P /= cp.maximum(cp.linalg.norm(P, axis=1, keepdims=True), 1e-12)
    pca_sim = np.empty(m, dtype=np.float32)
    for st in range(0, m, batch_size):
        en = min(st + batch_size, m)
        pca_sim[st:en] = cp.asnumpy(cp.sum(P[Q[st:en]] * P[C[st:en]], axis=1))

    genes = pd.DataFrame({
        "gene": a.var_names.astype(str).to_numpy(),
        "pca_hvg": hvgs,
    })
    metadata = {
        "n_genes_original": int(rna.n_vars),
        "n_genes_after_filter": int(a.n_vars),
        "n_genes_for_pca": int(hvgs.sum()),
        "n_pcs": int(dims),
        "normalisation": "library_size_10000_then_log1p",
        "full_rna_similarity": "cosine_log1p_all_genes_after_filter",
        "pca_similarity": "cosine_centered_PCA_on_log1p_expression",
        "hvg_flavor": "seurat" if a.n_vars > hvg else "all_genes",
    }
    del pca_input, a, P, Q, C
    cp.get_default_memory_pool().free_all_blocks()
    return full_sim, pca_sim, pca_cpu, genes, metadata


def rna_hit_for_k(query, candidate, rna_neighbours, k, n):
    """Whether candidate is among same-query top-k RNA PCA neighbours."""
    ids = (query.astype(np.int64) * n + candidate.astype(np.int64))
    rna_ids = (np.arange(n, dtype=np.int64)[:, None] * n
               + rna_neighbours[:, :k].astype(np.int64)).ravel()
    # RNA neighbour indices are sorted by similarity, but IDs are not sorted within queries.
    rna_ids.sort()
    ix = np.searchsorted(rna_ids, ids)
    matches = ix < len(rna_ids)
    return (matches & (rna_ids[np.minimum(ix, len(rna_ids) - 1)] == ids)).astype(np.uint8)


def overlap_for_k(ranks, q, n, sample_patches, encoders, k):
    """Calculate exact per-query shared-top-k overlap from the union pair ranks."""
    vote = (ranks > 0) & (ranks <= k)
    scores = {}
    summary = []
    for ia, ib in combinations(range(len(encoders)), 2):
        overlap = np.bincount(q[vote[:, ia] & vote[:, ib]], minlength=n).astype(np.float32)
        overlap *= (100.0 / k)
        key = f"{encoders[ia]} vs {encoders[ib]}"
        scores[key] = overlap
        summary.append({
            "k": k,
            "encoder_a": encoders[ia],
            "encoder_b": encoders[ib],
            "mean_overlap": float(overlap.mean()),
            "median_overlap": float(np.median(overlap)),
            "n_patches": n,
        })
    table = pd.DataFrame(scores)
    table.insert(0, "patch_index", sample_patches["patch_index"].to_numpy())
    table.insert(0, "local_row", sample_patches["local_row"].to_numpy())
    return table, summary


def make_pairs_df(sample, k, ranks, q, c, patches, full, pca, sim, spatial, rna_neigh):
    """Produce pair-level results for one k without redoing expensive computation."""
    vote_all = (ranks > 0) & (ranks <= k)
    agreement = vote_all.sum(axis=1).astype(np.uint8)
    included = agreement > 0
    subq, subc = q[included], c[included]
    subset_ranks, votes = ranks[included], vote_all[included]
    n = len(patches)
    cols = {
        "sample": sample,
        "k": np.uint8(k),
        "query": subq,
        "candidate": subc,
        "patch_a": patches["patch_index"].to_numpy()[subq],
        "patch_b": patches["patch_index"].to_numpy()[subc],
        "agreement": agreement[included],
        "rna_cosine_full": full[included],
        "rna_cosine_pca": pca[included],
        "rna_hit_pca": rna_hit_for_k(subq, subc, rna_neigh, k, n),
        "spatial_distance": spatial[included],
    }
    for e_idx, enc in enumerate(ENCODERS):
        cols[f"vote_{enc}"] = votes[:, e_idx].astype(np.uint8)
        cols[f"rank_{enc}"] = subset_ranks[:, e_idx]
        cols[f"sim_{enc}"] = sim[enc][included]
    return pd.DataFrame(cols)


def process_sample(sample, sample_embeddings, rna, table, out, args):
    t0 = time.perf_counter()
    n = rna.n_obs
    if n <= max(KS):
        raise ValueError(f"{n} RNA-positive patches; need >{max(KS)}")

    neighbours = {}
    for e in ENCODERS:
        neighbours[e] = exact_knn(sample_embeddings[e], max(KS), args.batch_size)
    t_knn = time.perf_counter()

    q, c, ranks = build_directed_pairs(neighbours, ENCODERS)
    assert len(q) == len(c) == len(ranks)
    assert np.all((ranks > 0).any(axis=1))
    t_pairs = time.perf_counter()
    # PyTorch and CuPy use different CUDA caching allocators. Release Torch cache
    # before RAPIDS loads RNA data onto the GPU.
    torch.cuda.empty_cache()

    full, pca, pca_array, genes, rna_meta = rna_preprocess_and_similarities(
        rna, q, c, args.n_pcs, args.hvg, args.min_cells_per_gene,
        args.pair_batch_size,
    )
    t_rna = time.perf_counter()
    individual_sim = gpu_encoder_cosines(sample_embeddings, q, c, args.pair_batch_size)
    rna_neigh = exact_knn(pca_array, max(KS), args.batch_size)
    t_similarity = time.perf_counter()

    if "spatial_x" in table.columns:
        xy = table[["spatial_x", "spatial_y"]].to_numpy(np.float32)
        spatial = np.linalg.norm(xy[q] - xy[c], axis=1).astype(np.float32)
    else:
        spatial = np.full(len(q), np.nan, dtype=np.float32)

    table.to_parquet(out / "aligned_patches.parquet", index=False, compression="zstd")
    # Preserve per-spot ST annotations without copying the full RNA counts matrix.
    # Rows are in exactly the same order as aligned_patches.parquet.
    obs = rna.obs.reset_index(drop=True).copy()
    omitted_obs = []
    for col in list(obs.columns):
        if pd.api.types.is_categorical_dtype(obs[col]):
            obs[col] = obs[col].astype(str)
        elif obs[col].dtype == object:
            # Parquet cannot reliably encode arbitrary nested Python objects.
            scalar = obs[col].dropna().map(lambda x: np.isscalar(x)).all()
            if scalar:
                obs[col] = obs[col].astype(str)
            else:
                obs.drop(columns=[col], inplace=True)
                omitted_obs.append(col)
    for reserved in ("barcode", "local_row"):
        if reserved in obs.columns:
            obs.rename(columns={reserved: f"rna_obs_{reserved}"}, inplace=True)
    obs.insert(0, "barcode", rna.obs_names.astype(str).to_numpy())
    obs.insert(0, "local_row", np.arange(n, dtype=np.int32))
    obs.to_parquet(out / "rna_obs.parquet", index=False, compression="zstd")
    del obs
    np.savez_compressed(out / "neighbours.npz", **neighbours)
    np.save(out / "rna_pca.npy", pca_array)
    np.save(out / "rna_pca_neighbours.npy", rna_neigh)
    genes.to_parquet(out / "rna_genes.parquet", index=False, compression="zstd")

    all_summary = []
    sizes = {}
    for k in KS:
        pairs_df = make_pairs_df(
            sample, k, ranks, q, c, table, full, pca,
            individual_sim, spatial, rna_neigh,
        )
        assert pairs_df["agreement"].between(1, len(ENCODERS)).all()
        assert (pairs_df[[f"vote_{e}" for e in ENCODERS]].sum(axis=1)
                == pairs_df["agreement"]).all()
        sizes[str(k)] = int(len(pairs_df))
        pairs_df.to_parquet(out / f"pairs_k{k}.parquet", index=False, compression="zstd")
        del pairs_df
        overlap_df, summary = overlap_for_k(ranks, q, n, table, ENCODERS, k)
        overlap_df.to_parquet(out / f"overlap_k{k}.parquet", index=False, compression="zstd")
        for row in summary:
            row["sample"] = sample
        all_summary.extend(summary)
    pd.DataFrame(all_summary).to_parquet(out / "overlap_summary.parquet", index=False, compression="zstd")

    meta = {
        "sample": sample,
        "n_patches_valid": int(n),
        "n_pairs_union_k50": int(len(q)),
        "n_pairs_by_k": sizes,
        "encoders": ENCODERS,
        "k_values": list(KS),
        "pair_directionality": "directed; (A,B) and (B,A) separate",
        "vote_rule": "encoder includes candidate in top-k cosine neighbours of query",
        "spatial_distance_unit": "native rna.obsm['spatial'] units; verify per ST platform",
        "rna_count_source": args.counts_layer or "X",
        "zero_count_spots_excluded": True,
        "gene_filter_min_cells": args.min_cells_per_gene,
        "rna_obs_columns_omitted": omitted_obs,
        "pca_hvg_threshold": args.hvg,
        "gpu": str(torch.cuda.get_device_name()),
        "package_versions": {
            "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__, "scanpy": sc.__version__,
            "rapids_singlecell": getattr(rsc, "__version__", "unknown"),
            "cupy": cp.__version__,
        },
        "time_seconds": {
            "histology_knn": round(t_knn - t0, 2),
            "directed_pair_construction": round(t_pairs - t_knn, 2),
            "rna_and_pca": round(t_rna - t_pairs, 2),
            "encoder_cosines_and_rna_knn": round(t_similarity - t_rna, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        **rna_meta,
    }
    json_dump(meta, out / "metadata.json")
    return meta


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU must be allocated")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    embeddings, patches, by_sample = load_atlas(args.cache_dir)
    samples = list(by_sample)
    if args.samples:
        unknown = set(args.samples) - set(by_sample)
        if unknown:
            raise ValueError(f"Unknown sample IDs: {sorted(unknown)}")
        samples = [s for s in samples if s in set(args.samples)]
    if args.limit is not None:
        samples = samples[:args.limit]
    LOG.info("%d samples selected; %d encoders; k=%s", len(samples), len(ENCODERS), KS)

    failed = []
    skipped = 0
    for sample in tqdm(samples, desc="HEST-1K samples"):
        final = args.output_dir / str(sample)
        if not args.overwrite and valid_output(final):
            skipped += 1
            continue
        staging = args.output_dir / f".{sample}.tmp.{uuid4().hex}"
        staging.mkdir()
        try:
            sample_E, rna, table = load_sample(
                sample, embeddings, patches, by_sample, args.hest_dir, args.counts_layer
            )
            meta = process_sample(sample, sample_E, rna, table, staging, args)
            files = [p.name for p in staging.iterdir() if p.is_file()]
            json_dump({"sample": sample, "files": files}, staging / "_SUCCESS.json")
            if final.exists():
                shutil.rmtree(final)
            os.replace(staging, final)
            LOG.info("%s done, %s pairs, %ss", sample, meta["n_pairs_by_k"], meta["time_seconds"]["total"])
        except Exception as exc:
            LOG.exception("Sample %s failed: %s", sample, exc)
            failed.append({"sample": str(sample), "error": repr(exc), "traceback": traceback.format_exc()})
            if args.strict:
                raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()

    # Reconstruct global summary from completed per-sample outputs (including resumed runs).
    complete = [args.output_dir / str(s) for s in samples if valid_output(args.output_dir / str(s))]
    summaries = [pd.read_parquet(d / "overlap_summary.parquet") for d in complete]
    if summaries:
        temp = args.output_dir / "agreement_summary.tmp.parquet"
        pd.concat(summaries, ignore_index=True).to_parquet(temp, index=False, compression="zstd")
        os.replace(temp, args.output_dir / "agreement_summary.parquet")
    json_dump({"selected_samples": len(samples), "completed_samples": len(complete),
               "skipped_complete": skipped, "failed": failed}, args.output_dir / "run_report.json")
    LOG.info("Complete %d/%d samples, skipped %d, failed %d", len(complete), len(samples), skipped, len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(run(parse_args()))
