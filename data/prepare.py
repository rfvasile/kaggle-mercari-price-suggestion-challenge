"""Raw CSVs -> train/test parquets with folds, shared by every ds_*.py."""

from pathlib import Path

import pandas as pd
import py7zr
from kaggle.api.kaggle_api_extended import KaggleApi

ID_COL = "id"
SUBMISSION_ID = "test_id"
RAW_IDS = {"train": "train_id", "test": "test_id"}

SPLITS = ("train", "test")


def data_dir(cfg) -> Path:
    """Keyed on the fold seed, so splits never overwrite each other."""
    return Path(cfg.datamount) / f"prepared_f{cfg.fold_seed}"


def assign_folds(cfg, df: pd.DataFrame) -> pd.DataFrame:
    """Classic KFold from cfg.fold_seed, shared by every model seed."""
    from sklearn.model_selection import KFold

    out = df.copy()
    out["fold"] = -1
    kf = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.fold_seed)
    for fold, (_, val_idx) in enumerate(kf.split(out, out[cfg.labels].to_numpy())):
        out.iloc[val_idx, out.columns.get_loc("fold")] = fold
    return out


def read_raw(raw: Path, split: str) -> pd.DataFrame:
    """split's raw rows, its id renamed to ID_COL."""

    with py7zr.SevenZipFile(raw / f"{split}.tsv.7z", mode="r") as archive:
        archive.extractall(path=raw)

    return pd.read_csv(raw / f"{split}.tsv", sep="\t").rename(columns={RAW_IDS[split]: ID_COL})


MISSING = "missing"
NO_DESCRIPTION = "No description yet"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fixes found by data/explore.py; same text handling for train and test."""
    out = df.copy()

    # Drop prices <= 0 (874 train rows): free items aren't real sales, and
    # log1p(0) = 0 would pull predictions down. Test has no price: kept whole.
    if "price" in out:
        out = out[out["price"] > 0].reset_index(drop=True)

    # Fill missing brand (42.7 %) and category (0.4 %) with one token: having no
    # brand is itself a signal (median 14 $), and encoders need a value.
    for col in ("brand_name", "category_name"):
        out[col] = out[col].fillna(MISSING)

    # Treat Mercari's placeholder (5.6 %) and the rare NaN as an empty
    # description, so the text model doesn't learn the placeholder as words.
    desc = out["item_description"].fillna("")
    out["item_description"] = desc.where(desc != NO_DESCRIPTION, "")

    return out


def build(cfg) -> None:
    """Raw CSVs -> parquets; a no-op once built, unless cfg.rebuild."""
    # Skip when already built
    out = data_dir(cfg)
    if all((out / f"{split}.parquet").exists() for split in SPLITS) and not cfg.rebuild:
        print(f"dataset already built at {out}")
        return

    # Download if missing
    raw = Path(cfg.raw_dir)
    if not raw.exists():
        print(f"downloading {cfg.competition} to {raw}")
        api = KaggleApi()
        api.authenticate()
        api.competition_download_files(cfg.competition, path=cfg.raw_dir, unzip=True)

    # Splits, train with folds
    print(f"building {out} from {raw}")
    out.mkdir(parents=True, exist_ok=True)
    # Clean before the folds, so every fold sees the same cleaned rows
    train = assign_folds(cfg, clean(read_raw(raw, "train")))
    print(f"fold sizes: {train['fold'].value_counts().sort_index().tolist()}")
    train.to_parquet(out / "train.parquet", index=False)
    clean(read_raw(raw, "test")).to_parquet(out / "test.parquet", index=False)
    print(f"built {out}: {len(train)} train rows")


def load(cfg, split: str = "train") -> pd.DataFrame:
    """One row per item; train carries its fold."""
    return pd.read_parquet(data_dir(cfg) / f"{split}.parquet")


if __name__ == "__main__":
    from importlib import import_module

    build(import_module("configs.default_config").cfg)
