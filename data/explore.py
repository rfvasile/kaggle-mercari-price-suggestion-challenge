"""Exploratory analysis of the Mercari train set: prints tables, saves plots to output/eda/."""

from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.prepare import load

OUT = Path("output/eda")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(import_module("configs.default_config").cfg)

    # Overview: catch wrong separators or columns with mixed types
    section("Shape and dtypes")
    print(df.shape)
    print(df.dtypes)
    print(df.head(3).T)

    # Missing values; "No description yet" is Mercari's placeholder
    # Essential for cleaning in data/prepare.py
    section("Missing values")
    missing = df.isna().mean().sort_values(ascending=False)
    print((missing * 100).round(2).astype(str) + " %")
    placeholder = (df["item_description"] == "No description yet").mean()
    print(f"'No description yet': {placeholder:.2%}")

    # Target: using log1p(price) for RMSLE, histograms with skew of the raw price
    # and near-bell shape after the log. Prices <= 0 are dropped.
    section("Price")
    print(df["price"].describe())
    zero = (df["price"] <= 0).sum()
    print(f"price <= 0: {zero} rows ({zero / len(df):.2%})")
    pos = df.loc[df["price"] > 0, "price"]
    log_price = np.log1p(pos)
    print(f"skew: raw {pos.skew():.2f}, log1p {log_price.skew():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(pos, bins=100)
    axes[0].set_title("price")
    axes[1].hist(log_price, bins=100)
    axes[1].set_title("log1p(price)")
    fig.savefig(OUT / "price.png", bbox_inches="tight")
    plt.close(fig)

    # Categories: "Women/Tops & Blouses/Blouse" -> three levels
    # Key for the MoE. If price levels differ a lot between top-level categories,
    # experts specialised per category could be useful. If all boxes look alike, a dense
    # model may do as well. Counts show whether some experts would get too few rows.
    section("Categories")
    levels = df["category_name"].fillna("missing/missing/missing").str.split("/", n=2, expand=True)
    df["cat1"], df["cat2"], df["cat3"] = levels[0], levels[1], levels[2]
    print(
        f"unique: full {df['category_name'].nunique()}, cat1 {df['cat1'].nunique()}, "
        f"cat2 {df['cat2'].nunique()}, cat3 {df['cat3'].nunique()}"
    )
    by_cat1 = df[df["price"] > 0].groupby("cat1")["price"].agg(["count", "median", "mean"])
    print(by_cat1.sort_values("count", ascending=False))

    fig, ax = plt.subplots(figsize=(12, 5))
    order = by_cat1.sort_values("median").index
    data = [np.log1p(df.loc[(df["cat1"] == c) & (df["price"] > 0), "price"]) for c in order]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=45, ha="right")
    ax.set_title("log1p(price) by top-level category")
    fig.savefig(OUT / "price_by_cat1.png", bbox_inches="tight")
    plt.close(fig)

    # Brands: is one of the strongest price signals, but with thousands of
    # brands most are rare. The coverage of the top brands tells whether an
    # embedding is needed or whether keeping the frequent ones is enough.
    section("Brands")
    brands = df["brand_name"].value_counts()
    print(f"unique brands: {len(brands)}")
    print(f"top 20 brands cover {brands.head(20).sum() / df['brand_name'].notna().sum():.2%} of branded rows")
    print(brands.head(20))

    # How much the brand alone moves the price. A wide spread of medians
    # (and a clear gap with unbranded items) means the brand deserves its own
    # embedding rather than being left to the text.
    sold = df[df["price"] > 0]
    top = brands.head(20).index
    by_brand = sold[sold["brand_name"].isin(top)].groupby("brand_name")["price"].median()
    print("median price, top 20 brands:")
    print(by_brand.sort_values(ascending=False))
    print(f"median price without brand: {sold.loc[sold['brand_name'].isna(), 'price'].median():.1f}")

    # Shipping (shipping=1: seller pays) - cheap features to add.
    section("Condition and shipping")
    for col in ("item_condition_id", "shipping"):
        print(df[df["price"] > 0].groupby(col)["price"].agg(["count", "median", "mean"]))

    # Text lengths
    # Choose the maximum sequence length for the text encoders (cover most
    # descriptions without wasting memory), and see whether length alone
    # already says something about price.
    section("Text lengths (words)")
    for col in ("name", "item_description"):
        words = df[col].fillna("").str.split().str.len()
        print(col, words.describe().round(1).to_dict())
        print(f"  corr with log1p(price): {np.corrcoef(words[df['price'] > 0], np.log1p(pos))[0, 1]:.3f}")

    # Folds: check if the folds share a similar distribution,
    # which is good since this leads to comparable valid scores.
    if "fold" in df:
        section("Folds")
        print(df.groupby("fold")["price"].agg(["count", "mean", "median"]))

    print(f"\nplots saved to {OUT.resolve()}")


if __name__ == "__main__":
    main()
