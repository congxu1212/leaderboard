import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_IRTNET_DATA_DIR = Path.home() / "Documents" / "IRTNet" / "data"


def is_irtnet_data_dir(data_dir):
    data_dir = Path(data_dir).expanduser()
    train_path = data_dir / "train.csv"
    if not train_path.exists():
        return False
    columns = set(pd.read_csv(train_path, nrows=0).columns)
    return {"model_id", "prompt_id", "label"}.issubset(columns)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_irtnet_data_dir(data_dir):
    data_dir = Path(data_dir or DEFAULT_IRTNET_DATA_DIR).expanduser().resolve()
    if not is_irtnet_data_dir(data_dir):
        raise FileNotFoundError(f"{data_dir} is not an IRTNet data directory.")
    return data_dir


def load_prompt_embeddings(data_dir):
    embeddings = torch.load(Path(data_dir) / "question_embeddings.pth", map_location="cpu")
    if not isinstance(embeddings, torch.Tensor):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)
    return embeddings.float()


def load_split(data_dir, split):
    path = Path(data_dir) / f"{split}.csv"
    df = pd.read_csv(path)
    needed = {"model_id", "prompt_id", "label"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return df


def make_response_loader(
    df,
    prompt_embeddings,
    *,
    batch_size,
    shuffle,
    include_relevance=False,
    knowledge_n=80,
    num_models=None,
):
    model_ids = torch.tensor(df["model_id"].astype(int).to_numpy(), dtype=torch.long)
    prompt_ids = torch.tensor(df["prompt_id"].astype(int).to_numpy(), dtype=torch.long)
    labels = torch.tensor(df["label"].astype(float).to_numpy(), dtype=torch.float32)
    if int(prompt_ids.max()) >= len(prompt_embeddings):
        raise ValueError("A prompt_id exceeds the available prompt embedding tensor length.")

    inferred_num_models = int(model_ids.max().item()) + 1
    num_models = int(num_models or inferred_num_models)
    if inferred_num_models > num_models:
        raise ValueError("A model_id exceeds the configured model one-hot dimension.")
    model_eye = torch.eye(num_models, dtype=torch.float32)
    prompt_embeddings = prompt_embeddings.float()

    if include_relevance:
        if "category_id" in df.columns:
            category_ids = torch.tensor(df["category_id"].astype(int).to_numpy(), dtype=torch.long)
        else:
            category_ids = torch.zeros(len(df), dtype=torch.long)
        if int(category_ids.max()) >= knowledge_n:
            knowledge_n = int(category_ids.max().item()) + 1
        knowledge_eye = torch.eye(knowledge_n, dtype=torch.float32)
        dataset = TensorDataset(model_ids, prompt_ids, category_ids, labels)

        def collate(batch):
            mids, pids, cids, ys = [torch.stack(values) for values in zip(*batch)]
            return model_eye[mids], prompt_embeddings[pids], knowledge_eye[cids], ys

    else:
        dataset = TensorDataset(model_ids, prompt_ids, labels)

        def collate(batch):
            mids, pids, ys = [torch.stack(values) for values in zip(*batch)]
            return model_eye[mids], prompt_embeddings[pids], ys

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)
    return loader, num_models, prompt_embeddings.shape[1], knowledge_n


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_true_binary = y_true >= 0.5
    y_pred_binary = y_pred >= 0.5
    out = {
        "rows": int(len(y_true)),
        "positive_rate": float(y_true_binary.mean()) if len(y_true) else 0.0,
        "accuracy": float(accuracy_score(y_true_binary, y_pred_binary)) if len(y_true) else 0.0,
        "mae": float(mean_absolute_error(y_true, y_pred)) if len(y_true) else 0.0,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))) if len(y_true) else 0.0,
    }
    if len(np.unique(y_true_binary)) == 2:
        out["auc"] = float(roc_auc_score(y_true_binary, y_pred))
    else:
        out["auc"] = None
    return out


def write_metadata(path, **metadata):
    path = Path(path)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def read_metadata(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
