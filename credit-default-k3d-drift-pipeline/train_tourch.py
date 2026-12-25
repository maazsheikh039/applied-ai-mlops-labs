"""Train a PyTorch MLP challenger, log to MLflow, and conditionally promote."""
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import CATEGORICAL, DATA, NUMERIC, TARGET, build_pipeline, data_md5

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "loan-default"
MODEL_NAME = "loan-default-classifier"
PROMOTION_MARGIN = 0.005


class LoanMLP(nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    torch.manual_seed(42)

    df = pd.read_csv(DATA)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET].to_numpy(dtype=np.float32)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pre = build_pipeline(nn.Identity()).named_steps["pre"]
    X_tr_proc = pre.fit_transform(X_tr)
    X_te_proc = pre.transform(X_te)
    if hasattr(X_tr_proc, "toarray"):
        X_tr_proc = X_tr_proc.toarray()
        X_te_proc = X_te_proc.toarray()

    x_tr_t = torch.tensor(X_tr_proc, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    x_te_t = torch.tensor(X_te_proc, dtype=torch.float32)

    loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=128, shuffle=True)
    model = LoanMLP(x_tr_t.shape[1])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    md5 = data_md5()

    with mlflow.start_run(run_name="torch_mlp") as run:
        for epoch in range(30):
            model.train()
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(xb)
            mean_loss = epoch_loss / len(x_tr_t)
            mlflow.log_metric("train_loss", mean_loss, step=epoch)

        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(x_te_t)).squeeze(1).numpy()

        auc = float(roc_auc_score(y_te, probs))
        mlflow.log_metric("roc_auc", auc)
        mlflow.set_tags({
            "model_family": "torch_mlp",
            "data_md5": md5,
            "train_rows": len(X_tr),
        })
        mlflow.pytorch.log_model(model, artifact_path="model")

    mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)

    champ_mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champ_auc = float(mlflow.get_run(champ_mv.run_id).data.metrics["roc_auc"])

    print(f"challenger v{mv.version} roc_auc={auc:.4f} vs champion v{champ_mv.version} roc_auc={champ_auc:.4f}")
    if auc >= champ_auc + PROMOTION_MARGIN:
        client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print("DECISION: PROMOTED challenger to @champion")
    else:
        print("DECISION: KEPT current @champion")


if __name__ == "__main__":
    main()
EOF
