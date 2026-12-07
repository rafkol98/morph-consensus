"""Map Xenium cell centroids to the original HEST encoder patches."""
import json
import re
from urllib.parse import unquote
from urllib.request import urlopen
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def download_segments(hest_dir, hest_ids):
    """Download only the exact cell segmentation files for the selected slides."""
    from huggingface_hub import hf_hub_download

    for hest_id in pd.unique(hest_ids):
        name = f"xenium_seg/{hest_id}_xenium_cell_seg.parquet"
        if not (Path(hest_dir) / name).is_file():
            hf_hub_download("MahmoodLab/hest", name, repo_type="dataset",
                            local_dir=str(hest_dir))


def read_patches(hest_dir, hest_id):
    """Read patch barcodes, top-left coordinates and width in H&E level-0 pixels."""
    import h5py

    path = Path(hest_dir) / "patches" / f"{hest_id}.h5"
    with h5py.File(path) as f:
        coords = f["coords"][:]
        key = "barcodes" if "barcodes" in f else "barcode"
        barcodes = f[key].asstr()[:].ravel()
        width = f["coords"].attrs.get("patch_size_level0")
        if width is None:
            # Older public HEST files store 0.5 µm/px images without a level-0 width.
            metrics_path = Path(hest_dir) / "metadata" / f"{hest_id}.json"
            with metrics_path.open() as stream:
                native_mpp = float(json.load(stream)["pixel_size_um_estimated"])
            width = round(f["img"].shape[1] * 0.5 / native_mpp)

    if len(coords) != len(barcodes) or not pd.Index(barcodes).is_unique:
        raise ValueError(f"{hest_id}: check patch barcodes and coordinates")
    if int(width) <= 0:
        raise ValueError(f"{hest_id}: invalid patch width {width}")
    return barcodes, coords, int(width)


def cell_memberships(barcodes, top_left, width, cell_ids, xy):
    """Include centroids on the left/top edges and exclude the right/bottom edges."""
    tree = cKDTree(xy)
    half = width / 2
    neighbours = tree.query_ball_point(top_left + half, half, p=np.inf)
    patch_idx = np.repeat(np.arange(len(barcodes)), [len(v) for v in neighbours])
    cell_idx = np.fromiter((i for ids in neighbours for i in ids), dtype=np.intp)
    offset = xy[cell_idx] - top_left[patch_idx]
    inside = ((offset >= 0) & (offset < width)).all(axis=1)
    return pd.DataFrame({
        "barcode": barcodes[patch_idx[inside]],
        "cell_id": cell_ids[cell_idx[inside]],
    })


def _read_cells(hest_dir, hest_id):
    import shapely

    path = Path(hest_dir) / "xenium_seg" / f"{hest_id}_xenium_cell_seg.parquet"
    shapes = pd.read_parquet(path)
    if "cell_id" in shapes.columns:
        shapes = shapes.set_index("cell_id")
    elif isinstance(shapes.index, pd.RangeIndex) and shapes.index.name is None:
        raise ValueError(f"{hest_id}: no stored cell ID. Inspect the Parquet schema.")
    ids = shapes.index.astype("string").str.strip()
    if ids.hasnans or not ids.is_unique:
        raise ValueError(f"{hest_id}: invalid or duplicate segmentation cell IDs")
    centres = shapely.centroid(shapely.from_wkb(shapes["geometry"].to_numpy()))
    xy = np.column_stack((shapely.get_x(centres), shapely.get_y(centres)))
    valid = np.isfinite(xy).all(axis=1)
    return pd.DataFrame(xy[valid], index=ids[valid], columns=["he_x", "he_y"])


def map_lung_patches(hest_dir, hest_ids):
    """Return one row per patch-cell membership and a separate index of all patches."""
    tables = []
    all_patches = []
    for hest_id in pd.unique(hest_ids):
        cells = _read_cells(hest_dir, hest_id)
        barcodes, coords, width = read_patches(hest_dir, hest_id)
        table = cell_memberships(barcodes, coords, width, cells.index.to_numpy(), cells.to_numpy())
        table.insert(0, "hest_id", hest_id)
        tables.append(table)
        all_patches.append(pd.DataFrame({"hest_id": hest_id, "barcode": barcodes}))
    return pd.concat(tables, ignore_index=True), pd.concat(all_patches, ignore_index=True)


def core_names_from_metadata(lung, metadata_lung, lookup_geo=False):
    """Find exact core names in HEST source fields. Leave unresolved IDs missing."""
    names = metadata_lung["sample"].dropna().astype(str).unique()
    pattern = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, names))
                         + r")(?![A-Za-z0-9])")
    fields = [c for c in lung if c in {"dataset_title", "subseries", "sample_title", "sample_name",
                                  "geo_accession", "gsm", "image_filename"} or c.startswith("download")]
    result = {}
    for _, row in lung.iterrows():
        source = unquote(" ".join(row[fields].dropna().astype(str)))
        hits = set(pattern.findall(source))
        if lookup_geo and not hits:
            accessions = set(re.findall(r"GSM\d+", source))
            if len(accessions) == 1:
                accession = accessions.pop()
                url = ("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?"
                       f"acc={accession}&targ=self&form=text&view=full")
                with urlopen(url, timeout=30) as response:
                    record = response.read().decode("utf-8")
                files = [unquote(line.split(" = ", 1)[-1]) for line in record.splitlines()
                         if line.startswith("!Sample_supplementary_file")]
                hits = set(pattern.findall(" ".join(files)))
        result[row["id"]] = hits.pop() if len(hits) == 1 else pd.NA
    return pd.Series(result, name="vannan_core").rename_axis("hest_id")


def add_vannan_labels(patch_cells, metadata_lung, core_map, label_col="final_CT"):
    """core_map maps each HEST ID to its source-confirmed Vannan core name."""
    left = patch_cells.copy()
    left["sample"] = left["hest_id"].map(core_map)
    missing = left.loc[left["sample"].isna(), "hest_id"].unique()
    if len(missing):
        raise ValueError(f"Missing Vannan core for {list(missing)}")
    labels = metadata_lung.loc[
        metadata_lung["sample"].isin(left["sample"].unique()),
        ["sample", "cell_id", label_col],
    ].rename(columns={label_col: "cell_type"}).copy()
    labels["cell_id"] = labels["cell_id"].astype("string").str.strip()
    out = left.merge(labels, on=["sample", "cell_id"], how="left", validate="many_to_one")
    counts = out.groupby("hest_id")["cell_type"].count()
    if counts.eq(0).any():
        raise ValueError(f"No annotated cells matched for {list(counts[counts.eq(0)].index)}")
    return out


def _layout_score(hest_cells, core_cells, shared_ids):
    """Fraction of queries whose nearest HEST reference is in Vannan's nearest five."""
    # Split by cell so that a cell cannot be its own nearest reference.
    take = np.random.default_rng(42).choice(len(shared_ids), min(2000, len(shared_ids)),
                                            replace=False)
    keys = shared_ids.take(take)
    h = hest_cells.loc[keys].to_numpy()
    v = core_cells.loc[keys].to_numpy()
    n = len(keys) // 2
    _, nearest = cKDTree(h[:n]).query(h[n:], k=1)
    _, neighbours = cKDTree(v[:n]).query(v[n:], k=5)
    return np.mean((nearest[:, None] == neighbours).any(axis=1))


def check_lung_cores(hest_dir, lung, metadata_lung, min_shared=100):
    """Return the proposed mapping and a table of barcode and spatial evidence.

    A default call compares each HEST slide with *all* Vannan cores, including
    controls. Use core_map_from_evidence to review these scores or reuse them.
    Naming conflicts and repeated assignments stay unresolved.
    These are practical review thresholds for this linkage, not statistical tests.
    """
    if min_shared < 20:
        raise ValueError("Use at least 20 shared IDs to compare spatial layouts")
    xy = next((cols for cols in (["x_centroid", "y_centroid"],
                                 ["adj_x_centroid", "adj_y_centroid"],
                                 ["super_adj_x_centroid", "super_adj_y_centroid"])
               if set(cols).issubset(metadata_lung.columns)), None)
    if xy is None:
        raise ValueError("Missing a pair of Vannan centroid columns")
    source = core_names_from_metadata(lung, metadata_lung)
    cores = {}
    for core, group in metadata_lung.dropna(subset=["sample", "cell_id"]).groupby("sample"):
        coords = group[xy].apply(pd.to_numeric, errors="coerce")
        coords.index = group["cell_id"].astype("string").str.strip()
        if not coords.index.is_unique:
            raise ValueError(f"{core}: duplicate Vannan cell IDs")
        cores[core] = coords.loc[np.isfinite(coords).all(axis=1)]

    rows = []
    for hest_id in source.index:
        hest = _read_cells(hest_dir, hest_id)
        for core, coords in cores.items():
            shared = hest.index.intersection(coords.index, sort=False)
            score = (_layout_score(hest, coords, shared)
                     if len(shared) >= min_shared else np.nan)
            rows.append((hest_id, core, len(shared), len(hest), len(coords), score))

    evidence = pd.DataFrame(rows, columns=["hest_id", "candidate", "shared_ids",
                                           "hest_cells", "vannan_cells", "layout_score"])
    evidence = evidence.sort_values(["hest_id", "layout_score", "shared_ids"],
                                    ascending=[True, False, False], ignore_index=True)
    evidence["source_core"] = evidence["hest_id"].map(source)
    return core_map_from_evidence(evidence), evidence


def core_map_from_evidence(evidence):
    """Select one spatial match per slide from the full, unrounded candidate table.

    Review rules: a score >=0.80, no other candidate scoring >=0.80, and
    a lead of >=0.20 over the next scored core. NaN marks unscored candidates.
    Conflicting source metadata or a core assigned twice leaves the map unresolved.
    """
    slides = pd.Index(evidence["hest_id"].unique(), name="hest_id")
    result = pd.Series(pd.NA, index=slides, dtype="string", name="vannan_core")
    for hest_id, group in evidence.groupby("hest_id"):
        ranked = group.dropna(subset=["layout_score"]).sort_values("layout_score", ascending=False)
        if ranked.empty:
            continue
        best = ranked.iloc[0]
        if best.layout_score < 0.80:
            continue
        if len(ranked) > 1:
            runner = ranked.iloc[1].layout_score
            if runner >= 0.80 or best.layout_score - runner < 0.20:
                continue
        if pd.isna(best.source_core) or best.source_core == best.candidate:
            result[hest_id] = best.candidate
    result.loc[result.notna() & result.duplicated(keep=False)] = pd.NA
    return result
