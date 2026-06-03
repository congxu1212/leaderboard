# train.py
import argparse
import logging
import pandas as pd
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from router import MIRT
import torch
import pickle
from irtnet_router_data import (
    load_prompt_embeddings,
    load_split,
    make_response_loader,
    resolve_irtnet_data_dir,
    write_metadata,
)

emb_name = "bert"


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_embeddings(embeddings_dir):
    with open(f"utils/{embeddings_dir}_embeddings/llm_embeddings.pkl", "rb") as f:
        llm_embeddings_data = pickle.load(f)
    llm_embeddings = {llm["index"]: np.array(llm["embedding"]) for llm in llm_embeddings_data}
    with open(f"utils/{embeddings_dir}_embeddings/query_embeddings.pkl", "rb") as f:
        query_embeddings_data = pickle.load(f)
    query_embeddings = {query["index"]: np.array(query["embedding"]) for query in query_embeddings_data}
    
    llm_id_map = pd.read_csv(f"utils/map/llm.csv", index_col="name").to_dict()["index"]
    query_id_map = pd.read_csv(f"utils/map/query.csv", index_col="question").to_dict()["index"]
    return llm_embeddings, query_embeddings, llm_id_map, query_id_map


def map_ids_to_vectors(data, llm_embeddings, query_embeddings, llm_id_map, query_id_map):
    llm_vectors = []
    query_vectors = []
    for _, row in data.iterrows():
        llm_id = llm_id_map[row["llm"]]
        query_id = query_id_map[row['question']]
        llm_vectors.append(llm_embeddings[llm_id])
        query_vectors.append(query_embeddings[query_id])
    return np.array(llm_vectors), np.array(query_vectors)


def get_embedding_dims(name):
    if name == "open":
        return 1536, 1536
    if name == "zhipu":
        return 512, 512
    if name == "bge":
        return 1024, 1024
    if name == "bert":
        return 768, 768
    raise ValueError(f"Unknown embedding name: {name}")


def train_legacy(args):
    train_data = pd.read_csv(args.train_path)
    test_data = pd.read_csv(args.eval_path)

    llm_embeddings, query_embeddings, llm_id_map, query_id_map = load_embeddings(args.emb_name)

    train_llm, train_query = map_ids_to_vectors(train_data, llm_embeddings, query_embeddings, llm_id_map, query_id_map)
    test_llm, test_query = map_ids_to_vectors(test_data, llm_embeddings, query_embeddings, llm_id_map, query_id_map)

    train_set = DataLoader(TensorDataset(
        torch.tensor(train_llm, dtype=torch.float32),
        torch.tensor(train_query, dtype=torch.float32),
        torch.tensor(train_data["performance"].values, dtype=torch.float32)
    ), batch_size=args.batch_size, shuffle=True)

    test_set = DataLoader(TensorDataset(
        torch.tensor(test_llm, dtype=torch.float32),
        torch.tensor(test_query, dtype=torch.float32),
        torch.tensor(test_data["performance"].values, dtype=torch.float32)
    ), batch_size=args.batch_size, shuffle=False)

    query_dim, llm_dim = get_embedding_dims(args.emb_name)
    cdm = MIRT.MIRT(llm_dim, query_dim, args.latent_dim)
    device = get_device()
    print(f"Using device: {device}")
    cdm.train(train_set, test_set, epoch=args.epochs, device=device, lr=args.lr)
    cdm.save(args.model_path)


def train_irtnet(args):
    data_dir = resolve_irtnet_data_dir(args.data_dir)
    train_data = load_split(data_dir, "train")
    val_data = load_split(data_dir, "val")
    prompt_embeddings = load_prompt_embeddings(data_dir)

    train_set, llm_dim, query_dim, _ = make_response_loader(
        train_data,
        prompt_embeddings,
        batch_size=args.batch_size,
        shuffle=True,
        include_relevance=False,
    )
    val_set, _, _, _ = make_response_loader(
        val_data,
        prompt_embeddings,
        batch_size=args.batch_size,
        shuffle=False,
        include_relevance=False,
    )

    cdm = MIRT.MIRT(llm_dim, query_dim, args.latent_dim)
    device = get_device()
    print(f"Using IRTNet data: {data_dir}")
    print(f"Rows: train={len(train_data)}, val={len(val_data)}")
    print(f"Dims: llm_dim={llm_dim}, query_dim={query_dim}, latent_dim={args.latent_dim}")
    print(f"Using device: {device}")
    cdm.train(train_set, val_set, epoch=args.epochs, device=device, lr=args.lr)
    cdm.save(args.model_path)
    write_metadata(
        f"{args.model_path}.irtnet_meta.json",
        router="mirt",
        data_dir=str(data_dir),
        llm_dim=llm_dim,
        query_dim=query_dim,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        model_path=args.model_path,
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train the MIRT router.")
    parser.add_argument("--data_dir", default=None, help="IRTNet data directory. If omitted, uses legacy data/*.csv.")
    parser.add_argument("--emb_name", default=emb_name)
    parser.add_argument("--train_path", default="data/train.csv")
    parser.add_argument("--eval_path", default="data/test1.csv")
    parser.add_argument("--model_path", default=f"mirt_{emb_name}.snapshot")
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--latent_dim", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.INFO)
    args = parse_args()
    if args.data_dir:
        train_irtnet(args)
    else:
        train_legacy(args)
