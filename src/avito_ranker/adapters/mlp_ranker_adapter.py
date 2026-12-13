import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class MlpRankerAdapter:
    """PyTorch MLP ranker with pointwise, pairwise and listwise objectives."""

    def __init__(
        self, params: dict[str, Any] | None = None, *, on_epoch: Callable[[int], None] | None = None
    ) -> None:
        self._on_epoch = on_epoch
        defaults: dict[str, Any] = {
            "hidden_dims": [256, 128, 64],
            "dropout": 0.2,
            "lr": 1e-3,
            "epochs": 15,
            "batch_size": 4096,
            "device": "cuda",
            "seed": 42,
            "loss": "mse",
            "groups_per_batch": 64,
            "target_temperature": 1.0,
        }
        self._params = {**defaults, **(params or {})}
        if self._params["loss"] not in {"mse", "listnet", "pairwise"}:
            raise ValueError(f"Unknown MLP loss: {self._params['loss']}")
        if float(self._params["target_temperature"]) <= 0:
            raise ValueError("ListNet target temperature must be positive.")
        self._imputer = SimpleImputer(strategy="median")
        self._scaler = StandardScaler()
        self._net: Any = None
        self._training_history: list[dict[str, float]] = []

    @property
    def training_history(self) -> list[dict[str, float]]:
        """Return per-epoch training and validation measurements from the latest fit."""
        return list(self._training_history)

    def get_params(self) -> dict[str, Any]:
        """Return adapter parameters."""
        return {"adapter": "mlp_ranker", **self._params}

    def fit(
        self,
        x_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        train_groups: NDArray[np.int64],
        x_val: NDArray[np.float64] | None = None,
        y_val: NDArray[np.float64] | None = None,
        val_groups: NDArray[np.int64] | None = None,
    ) -> None:
        """Fit PyTorch MLP on scaled numeric features."""
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(int(self._params["seed"]))
        self._training_history = []
        device = torch.device(self._params["device"] if torch.cuda.is_available() else "cpu")
        if self._params["device"] == "cuda" and device.type != "cuda":
            raise RuntimeError("CUDA was requested but is unavailable.")

        x_tr = self._scaler.fit_transform(self._imputer.fit_transform(x_train)).astype(np.float32)
        y_tr = y_train.astype(np.float32)

        layers: list[Any] = []
        in_dim = x_tr.shape[1]
        for h_dim in self._params["hidden_dims"]:
            layers.extend(
                [
                    nn.Linear(in_dim, int(h_dim)),
                    nn.LayerNorm(int(h_dim)),
                    nn.SiLU(),
                    nn.Dropout(float(self._params["dropout"])),
                ]
            )
            in_dim = int(h_dim)
        layers.append(nn.Linear(in_dim, 1))
        self._net = nn.Sequential(*layers).to(device)

        optimizer = torch.optim.AdamW(self._net.parameters(), lr=float(self._params["lr"]))
        if self._params["loss"] == "mse":
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                batch_size=int(self._params["batch_size"]),
                shuffle=True,
            )
        else:
            if np.any(train_groups <= 0) or int(np.sum(train_groups)) != len(y_tr):
                raise ValueError("Training group sizes must be positive and sum to row count.")
            offsets = np.concatenate(([0], np.cumsum(train_groups)))
            loader = DataLoader(
                torch.arange(len(train_groups)),
                batch_size=int(self._params["groups_per_batch"]),
                shuffle=True,
            )

        if x_val is not None and (y_val is None or val_groups is None):
            raise ValueError("Validation features require labels and group sizes.")
        if val_groups is not None and (
            np.any(val_groups <= 0) or y_val is None or int(np.sum(val_groups)) != len(y_val)
        ):
            raise ValueError("Validation group sizes must be positive and sum to row count.")

        for epoch in range(int(self._params["epochs"])):
            self._net.train()
            total_loss = 0.0
            total_weight = 0
            for batch in loader:
                optimizer.zero_grad()
                if self._params["loss"] == "mse":
                    bx, by = batch
                    bx, by = bx.to(device), by.to(device)
                    loss = nn.functional.mse_loss(self._net(bx).squeeze(-1), by)
                    weight = len(by)
                else:
                    group_indices = batch.numpy()
                    groups_x = [
                        torch.from_numpy(x_tr[offsets[i] : offsets[i + 1]]) for i in group_indices
                    ]
                    groups_y = [
                        torch.from_numpy(y_tr[offsets[i] : offsets[i + 1]]) for i in group_indices
                    ]
                    padded_x = nn.utils.rnn.pad_sequence(groups_x, batch_first=True).to(device)
                    padded_y = nn.utils.rnn.pad_sequence(groups_y, batch_first=True).to(device)
                    lengths = torch.tensor([len(group) for group in groups_y], device=device)
                    mask = (
                        torch.arange(padded_y.shape[1], device=device)[None, :] < lengths[:, None]
                    )
                    scores = self._net(padded_x).squeeze(-1)
                    if self._params["loss"] == "pairwise":
                        pairs = (
                            mask[:, :, None]
                            & mask[:, None, :]
                            & (padded_y[:, :, None] > padded_y[:, None, :])
                        )
                        if not pairs.any():
                            continue
                        margins = (scores[:, :, None] - scores[:, None, :])[pairs]
                        loss = nn.functional.softplus(-margins).mean()
                        weight = margins.numel()
                    else:
                        targets = (
                            padded_y / float(self._params["target_temperature"])
                        ).masked_fill(~mask, -torch.inf)
                        target_probs = torch.softmax(targets, dim=1)
                        masked_scores = scores.masked_fill(~mask, -torch.inf)
                        log_probs = torch.log_softmax(masked_scores, dim=1).masked_fill(~mask, 0.0)
                        loss = -(target_probs * log_probs).sum(dim=1).mean()
                        weight = len(groups_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * weight
                total_weight += weight

            if not total_weight:
                raise ValueError("The training objective found no usable examples.")
            metrics = {"epoch": float(epoch + 1), "train_loss": total_loss / total_weight}
            if x_val is not None and y_val is not None and val_groups is not None:
                scores = self.predict(x_val)
                metrics.update(self._validation_metrics(y_val, scores, val_groups))
            self._training_history.append(metrics)
            if self._on_epoch is not None:
                self._on_epoch(epoch + 1)

    def _validation_metrics(
        self,
        targets: NDArray[np.float64],
        scores: NDArray[np.float64],
        group_sizes: NDArray[np.int64],
    ) -> dict[str, float]:
        offsets = np.concatenate(([0], np.cumsum(group_sizes)))
        losses = []
        positive_losses = []
        ndcg_scores = []
        discounts = 1.0 / np.log2(np.arange(2, 12))
        for start, end in zip(offsets[:-1], offsets[1:], strict=True):
            y = targets[start:end]
            pred = scores[start:end]
            group_loss = None
            if self._params["loss"] == "listnet":
                scaled_y = y / float(self._params["target_temperature"])
                probabilities = np.exp(scaled_y - np.logaddexp.reduce(scaled_y))
                group_loss = float(-np.dot(probabilities, pred - np.logaddexp.reduce(pred)))
            elif self._params["loss"] == "pairwise":
                pairs = y[:, None] > y[None, :]
                if pairs.any():
                    margins = (pred[:, None] - pred[None, :])[pairs]
                    group_loss = float(np.logaddexp(0.0, -margins).mean())
            if group_loss is not None:
                losses.append(group_loss)
                if np.max(y) > 0:
                    positive_losses.append(group_loss)
            if np.max(y) > 0:
                order = np.argsort(-pred, kind="stable")[:10]
                ideal = np.sort(y)[::-1][:10]
                ndcg_scores.append(
                    float(
                        np.dot(y[order], discounts[: len(order)])
                        / np.dot(ideal, discounts[: len(ideal)])
                    )
                )
        if self._params["loss"] == "mse":
            validation_loss = float(np.mean((targets - scores) ** 2))
            positive_rows = np.repeat(
                [
                    np.max(targets[start:end]) > 0
                    for start, end in zip(offsets[:-1], offsets[1:], strict=True)
                ],
                group_sizes,
            )
            positive_loss = (
                float(np.mean((targets[positive_rows] - scores[positive_rows]) ** 2))
                if positive_rows.any()
                else 0.0
            )
        else:
            validation_loss = float(np.mean(losses)) if losses else 0.0
            positive_loss = float(np.mean(positive_losses)) if positive_losses else 0.0
        return {
            "validation_loss": validation_loss,
            "validation_positive_loss": positive_loss,
            "validation_ndcg_at_10": float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        }

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict relevance scores."""
        import torch

        if self._net is None:
            raise RuntimeError("MlpRankerAdapter must be fitted before predict.")
        device = next(self._net.parameters()).device
        batch_size = int(self._params["batch_size"])
        preds = np.empty(x.shape[0], dtype=np.float64)
        self._net.eval()
        with torch.no_grad():
            for start in range(0, x.shape[0], batch_size):
                batch = x[start : start + batch_size]
                scaled = self._scaler.transform(self._imputer.transform(batch)).astype(np.float32)
                scores = self._net(torch.from_numpy(scaled).to(device)).squeeze(-1)
                preds[start : start + len(batch)] = scores.cpu().numpy()
        return preds

    def get_feature_importance(self, feature_names: list[str]) -> dict[str, float] | None:
        """Feature importance not computed for MLP."""
        return None

    def save_artifacts(self, output_dir: Path) -> list[Path]:
        """Save network weights and fitted preprocessing objects."""
        import torch

        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / "mlp_ranker.pt"
        torch.save(self._net.state_dict(), model_path)
        preprocessing_path = output_dir / "mlp_preprocessing.pkl"
        with preprocessing_path.open("wb") as file:
            pickle.dump({"imputer": self._imputer, "scaler": self._scaler}, file)
        return [model_path, preprocessing_path]
