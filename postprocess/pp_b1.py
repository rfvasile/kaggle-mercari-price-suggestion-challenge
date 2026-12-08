"""b1 decoder: the probabilities are the predictions."""

import numpy as np
import pandas as pd

from metrics.metric_b1 import pred_col
from postprocess.pp_t0 import sweep_params, write_submission

__all__ = ["post_process_pipeline", "sweep_params", "write_submission"]


def post_process_pipeline(cfg, row_df: pd.DataFrame, probs, item_df: pd.DataFrame) -> pd.DataFrame:
    """Rows are items here, so `probs` lines up with item_df; one column per label."""
    probs = np.asarray(probs).reshape(len(item_df), len(cfg.labels))
    return item_df.assign(**{pred_col(label): probs[:, j] for j, label in enumerate(cfg.labels)})
