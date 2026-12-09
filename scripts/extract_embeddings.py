#!/usr/bin/env python3
"""Export embeddings from pre-cropped HEST-1K patches for the consensus analyses.

Use CUDA PyTorch, TRIDENT with the study encoder checkpoints, h5py, Pillow,
NumPy, pandas and PyArrow.
"""

import argparse
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from PIL import Image


ENCODERS = (
    "uni_v2", "phikon_v2", "conch_v1", "virchow2",
    "genbio-pathfm", "conch_v15", "gigapath", "hoptimus1",
)


def patch_images(file):
    for key in ("img", "imgs", "images"):
        if key in file:
            return file[key]
    raise ValueError(f"{file.filename}: missing patch images")


def patch_table(paths):
    tables = []
    for path in paths:
        with h5py.File(path, "r") as file:
            count = len(patch_images(file))
            key = "barcodes" if "barcodes" in file else "barcode"
            barcodes = file[key].asstr()[:].reshape(-1)
            if not count or len(barcodes) != count or file["coords"].shape != (count, 2):
                raise ValueError(f"{path}: inconsistent patch images, barcodes or coordinates")
        tables.append(pd.DataFrame({
            "sample_id": path.stem,
            "patch_index": np.arange(count, dtype=np.int64),
            "barcode": barcodes,
        }))
    return pd.concat(tables, ignore_index=True), [len(table) for table in tables]


class PatchImages:
    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index].astype(np.uint8)))


def extract_encoder(name, paths, counts, output):
    import torch
    from torch.utils.data import DataLoader
    from trident.patch_encoder_models import encoder_factory

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def seed():
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

    seed()
    encoder = encoder_factory(name).eval().to("cuda")
    total = sum(counts)
    offset = 0
    matrix = None
    with torch.inference_mode():
        for path, count in zip(paths, counts, strict=True):
            seed()
            print(f"{name}: {path.stem} ({count} patches)", flush=True)
            with h5py.File(path, "r") as file:
                images = patch_images(file)
                if len(images) != count:
                    raise ValueError(f"{path}: patch count changed")
                dataset = PatchImages(images, encoder.eval_transforms)
                for batch in DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0):
                    values = encoder(batch.to("cuda")).float().cpu().numpy()
                    if values.ndim != 2 or values.shape[0] != len(batch) or not values.shape[1]:
                        raise ValueError(f"{name}: expected one feature vector per patch")
                    if not np.isfinite(values).all():
                        raise ValueError(f"{name}: non-finite embeddings in {path.stem}")
                    if matrix is None:
                        matrix = np.lib.format.open_memmap(
                            output, mode="w+", dtype=np.float32, shape=(total, values.shape[1])
                        )
                    if values.shape[1] != matrix.shape[1]:
                        raise ValueError(f"{name}: embedding dimension changed")
                    matrix[offset:offset + len(values)] = values
                    offset += len(values)
    if offset != total:
        raise ValueError(f"{name}: wrote {offset} of {total} patches")
    matrix.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-dir", type=Path, required=True, help="HEST-1K patches directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for merged files")
    parser.add_argument("--samples", nargs="+", help="Sample IDs. Defaults to all patch files.")
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, default=ENCODERS)
    args = parser.parse_args()

    paths = sorted(
        (path for path in args.patch_dir.glob("*.h5") if path.is_file()),
        key=lambda path: path.stem,
    )
    if args.samples:
        requested = set(args.samples)
        paths = [path for path in paths if path.stem in requested]
        if missing := requested.difference(path.stem for path in paths):
            parser.error(f"Patch files not found for: {', '.join(sorted(missing))}")
    if not paths:
        parser.error(f"No .h5 patch files in {args.patch_dir}")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    table, counts = patch_table(paths)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staging = Path(temporary) / "merged"
        staging.mkdir()
        for encoder in dict.fromkeys(args.encoders):
            extract_encoder(encoder, paths, counts, staging / f"{encoder}.npy")
            table.to_parquet(staging / f"{encoder}_patches.parquet", index=False)
        staging.rename(args.output_dir)


if __name__ == "__main__":
    main()
