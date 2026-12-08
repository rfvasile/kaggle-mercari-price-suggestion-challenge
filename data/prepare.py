"""Raw CSVs -> train/test parquets with folds, shared by every ds_*.py."""

from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ID_COL = "id"
SUBMISSION_ID = "test_id"
RAW_IDS = {"train": "train_id", "test": "test_id"}

SPLITS = ("train", "test")


def data_dir(cfg) -> Path:
    """Keyed on the fold seed, so splits never overwrite each other."""
    return Path(cfg.datamount) / f"prepared_f{cfg.fold_seed}"


def assign_folds(cfg, df: pd.DataFrame) -> pd.DataFrame:
    """Stratified folds from cfg.fold_seed, shared by every model seed."""
    raise NotImplementedError()


def read_raw(raw: Path, split: str) -> pd.DataFrame:
    """split's raw rows, its id renamed to ID_COL."""
    return pd.read_csv(raw / f"{split}.csv").rename(columns={RAW_IDS[split]: ID_COL})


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
        api = KaggleApi()
        api.authenticate()
        api.competition_download_files(cfg.competition, path=cfg.raw_dir, unzip=True)

    # Splits, train with folds
    out.mkdir(parents=True, exist_ok=True)
    train = assign_folds(cfg, read_raw(raw, "train"))
    train.to_parquet(out / "train.parquet", index=False)
    read_raw(raw, "test").to_parquet(out / "test.parquet", index=False)
    print(f"built {out}: {len(train)} train rows")


def load(cfg, split: str = "train") -> pd.DataFrame:
    """One row per item; train carries its fold."""
    return pd.read_parquet(data_dir(cfg) / f"{split}.parquet")


# %%
if __name__ == "__main__":
    from importlib import import_module

    build(import_module("configs.default_config").cfg)
