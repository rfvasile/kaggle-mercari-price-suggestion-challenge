"""t0 model: an MLP, BCE on one logit per label."""

from torch import nn

CFG_KEYS = {"hidden", "dropout"}


class Net(nn.Module):
    def __init__(self, dataset, cfg, mode="train"):
        super().__init__()
        n_features = dataset.features.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(n_features, cfg.hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, len(cfg.labels)),
        )
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, batch):
        # Logits; loss when labelled
        logits = self.mlp(batch["features"]).float()
        out = {"logits": logits}
        if "target" in batch:
            out["loss"] = self.loss_fn(logits, batch["target"])
        return out
