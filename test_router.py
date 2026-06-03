import json
import pandas as pd
import numpy as np
from router import NIRT, MIRT
import torch
import pickle
import argparse
from pathlib import Path
from irtnet_router_data import (
    binary_metrics,
    is_irtnet_data_dir,
    load_prompt_embeddings,
    make_response_loader,
    read_metadata,
    resolve_irtnet_data_dir,
)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()

config = {
    'glm_4_air': {
        'input_cost': 0.137e-6,
        'output_cost': 0.137e-6
    },
    'glm_4_flash': {
        'input_cost': 0.0137e-6,
        'output_cost': 0.0137e-6
    },
    'glm_4_plus': {
        'input_cost': 6.85e-6,
        'output_cost': 6.85e-6
    },
    'gpt_4o': {
        'input_cost': 2.5e-6,
        'output_cost': 10e-6
    },
    'gpt_4o_mini': {
        'input_cost': 0.15e-6,
        'output_cost': 0.6e-6
    },
    'gpt_4o_mini_cot': {
        'input_cost': 0.15e-6,
        'output_cost': 0.6e-6
    },
    'deepseek_coder': {
        'input_cost': 0.14e-6,
        'output_cost': 0.28e-6
    },
    'deepseek_chat': {
        'input_cost': 0.14e-6,
        'output_cost': 0.28e-6
    },
    'qwen25_32b_int4': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'qwen25_7b_instruct': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'qwen25_72b_instruct': {
        'input_cost': 1.08e-6,
        'output_cost': 1.08e-6
    },
    'qwq_32b_preview': {
        'input_cost': 1.2e-6,
        'output_cost': 1.2e-6
    },
    'qwen25_math_7b_instruct': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'llama31_8b_instruct': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'llama31_70b_instruct': {
        'input_cost': 0.792e-6,
        'output_cost': 0.792e-6
    },
    'llama31_405b_instruct': {
        'input_cost': 3.15e-6,
        'output_cost': 3.15e-6
    },
    'mixtral_8x7b_instruct': {
        'input_cost': 0.54e-6,
        'output_cost': 0.54e-6
    },
    'mistral_7b_instruct_v02': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'ministral_8b_instruct_2410': {
        'input_cost': 0.1e-6,
        'output_cost': 0.2e-6
    },
    'gemini15_flash': {
        'input_cost': 0.075e-6,
        'output_cost': 0.3e-6
    },
    'claude35_haiku20241022': {
        'input_cost': 0.8e-6,
        'output_cost': 4e-6
    },
}


def load_embeddings(embeddings_dir):
    with open(f"utils/{embeddings_dir}_embeddings/llm_embeddings.pkl", "rb") as f:
        llm_embeddings_data = pickle.load(f)
    llm_embeddings = {llm["index"]: np.array(llm["embedding"]) for llm in llm_embeddings_data}
    
    with open(f"utils/{embeddings_dir}_embeddings/query_embeddings.pkl", "rb") as f:
        query_embeddings_data = pickle.load(f)
    query_embeddings = {query["index"]: np.array(query["embedding"]) for query in query_embeddings_data}
    
    with open(f"utils/relevance/relevance_vectors_cluster_test_{embeddings_dir}.pkl", "rb") as f:
        relevance_embeddings_data = pickle.load(f)
    relevance_embeddings = {relevance["index"]: np.array(relevance["relevance_vector"]) for relevance in relevance_embeddings_data}
    
    with open(f"utils/cold/test_avg_embeddings_{embeddings_dir}.pkl", "rb") as f:
        cold_embeddings_data = pickle.load(f)
    cold_embeddings = {cold["index"]: np.array(cold["avg_embedding"]) for cold in cold_embeddings_data}
    
    llm_id_map = pd.read_csv(f"utils/map/llm.csv", index_col="name").to_dict()["index"]
    query_id_map = pd.read_csv(f"utils/map/query.csv", index_col="question").to_dict()["index"]
    return llm_embeddings, query_embeddings, cold_embeddings, relevance_embeddings, llm_id_map, query_id_map


def map_ids_to_vectors(llm_name, question, llm_embeddings, query_embeddings, cold_embeddings, relevance_embeddings, llm_id_map, query_id_map):
    llm_id = llm_id_map[llm_name]
    query_id = query_id_map[question]
    return np.array(llm_embeddings[llm_id]), np.array(query_embeddings[query_id]), np.array(cold_embeddings.get(query_id, np.zeros_like(query_embeddings[query_id]))), np.array(relevance_embeddings.get(query_id, np.ones(25)))




def resolve_test_path(data_dir, test_path):
    test_path = Path(test_path).expanduser()
    if test_path.exists():
        return test_path
    if test_path.suffix != ".csv":
        test_path = test_path.with_suffix(".csv")
    candidate = Path(data_dir) / test_path.name
    if not candidate.exists():
        raise FileNotFoundError(f"Could not find test split {candidate}")
    return candidate


def infer_irtnet_metadata(router, model_path):
    state = torch.load(model_path, map_location="cpu")
    if router == "mirt":
        latent_dim, llm_dim = state["theta.weight"].shape
        query_dim = state["a.weight"].shape[1]
        return {
            "router": "mirt",
            "llm_dim": int(llm_dim),
            "query_dim": int(query_dim),
            "latent_dim": int(latent_dim),
        }
    if router == "nirt":
        knowledge_dim, llm_dim = state["model_emb.weight"].shape
        query_dim = state["k_difficulty.weight"].shape[1]
        return {
            "router": "nirt",
            "llm_dim": int(llm_dim),
            "query_dim": int(query_dim),
            "knowledge_dim": int(knowledge_dim),
        }
    raise ValueError(f"Unsupported IRTNet router: {router}")


def summarize_routing(predictions):
    records = []
    for prompt_id, group in predictions.groupby("prompt_id", sort=False):
        selected = group.loc[group["probability"].idxmax()]
        labels = group["label"].astype(float)
        records.append(
            {
                "prompt_id": int(prompt_id),
                "category": selected.get("category", ""),
                "selected_model_id": int(selected["model_id"]),
                "selected_model_name": selected.get("model_name", ""),
                "selected_probability": float(selected["probability"]),
                "selected_label": float(selected["label"]),
                "selected_success": bool(selected["label"] >= 0.5),
                "oracle_label": float(labels.max()),
                "oracle_success": bool(labels.max() >= 0.5),
                "random_expected_label": float(labels.mean()),
                "candidate_models": int(group["model_id"].nunique()),
            }
        )
    routing = pd.DataFrame(records)

    def summarize(group):
        return {
            "prompts": int(len(group)),
            "mean_selected_label": float(group["selected_label"].mean()),
            "success_at_threshold": float(group["selected_success"].mean()),
            "oracle_mean_label": float(group["oracle_label"].mean()),
            "oracle_success_at_threshold": float(group["oracle_success"].mean()),
            "random_expected_label": float(group["random_expected_label"].mean()),
            "mean_candidate_models": float(group["candidate_models"].mean()),
        }

    overall = summarize(routing)
    by_category = {
        str(category): summarize(group)
        for category, group in routing.groupby("category", sort=True)
    }
    return routing, overall, by_category


def main_irtnet(router, emb_name, test_path, data_dir, model_path, batch_size, output_dir):
    data_dir = resolve_irtnet_data_dir(data_dir)
    test_csv = resolve_test_path(data_dir, test_path)
    test_data = pd.read_csv(test_csv)
    prompt_embeddings = load_prompt_embeddings(data_dir)
    model_path = model_path or f"{router}_{emb_name}.snapshot"
    meta_path = f"{model_path}.irtnet_meta.json"
    metadata = read_metadata(meta_path) if Path(meta_path).exists() else infer_irtnet_metadata(router, model_path)

    include_relevance = router == "nirt"
    knowledge_dim = int(metadata.get("knowledge_dim", 80))
    loader, _, _, _ = make_response_loader(
        test_data,
        prompt_embeddings,
        batch_size=batch_size,
        shuffle=False,
        include_relevance=include_relevance,
        knowledge_n=knowledge_dim,
        num_models=int(metadata["llm_dim"]),
    )

    if router == "nirt":
        cdm = NIRT.NIRT(int(metadata["llm_dim"]), int(metadata["query_dim"]), knowledge_dim)
        cdm.load(model_path)
    elif router == "mirt":
        cdm = MIRT.MIRT(int(metadata["llm_dim"]), int(metadata["query_dim"]), int(metadata["latent_dim"]))
        cdm.load(model_path)
    else:
        raise ValueError("--data_dir IRTNet mode supports --router mirt or --router nirt.")

    probabilities = []
    labels = []
    if router == "nirt":
        for llm_vec, query_vec, relevance_vec, y in loader:
            probabilities.extend(cdm.generate(llm_vec, query_vec, relevance_vec, device=device))
            labels.extend(y.tolist())
    else:
        for llm_vec, query_vec, y in loader:
            probabilities.extend(cdm.generate(llm_vec, query_vec, device=device))
            labels.extend(y.tolist())

    predictions = test_data.copy()
    predictions["probability"] = probabilities
    predictions["binary_label"] = predictions["label"].astype(float) >= 0.5
    predictions["binary_prediction"] = predictions["probability"].astype(float) >= 0.5

    row_metrics = binary_metrics(labels, probabilities)
    routing, routing_overall, routing_by_category = summarize_routing(predictions)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"{router}_predictions_{test_csv.stem}.csv"
    routing_path = output_dir / f"{router}_routing_{test_csv.stem}.csv"
    metrics_path = output_dir / f"{router}_metrics_{test_csv.stem}.json"
    predictions.to_csv(predictions_path, index=False)
    routing.to_csv(routing_path, index=False)
    metrics = {
        "router": router,
        "data_dir": str(data_dir),
        "test_path": str(test_csv),
        "model_path": str(model_path),
        "metadata": metadata,
        "row_metrics": row_metrics,
        "routing_overall": routing_overall,
        "routing_by_category": routing_by_category,
        "predictions_path": str(predictions_path),
        "routing_path": str(routing_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    print(f"device: {device}")
    print(f"IRTNet test data: {test_csv}")
    print(f"model_path: {model_path}")
    print(f"row_metrics: {json.dumps(row_metrics, sort_keys=True)}")
    print(f"routing_overall: {json.dumps(routing_overall, sort_keys=True)}")
    print(f"metrics_path: {metrics_path}")
    print(f"predictions_path: {predictions_path}")
    print(f"routing_path: {routing_path}")


def main(router, emb_name, test_path, a, lamda):
    test_data = pd.read_csv(f"data/{test_path}.csv")
    llm_embeddings, query_embeddings, cold_embeddings, relevance_embeddings, llm_id_map, query_id_map = load_embeddings(emb_name)
    
    llms = [
        'glm_4_air',
        'glm_4_flash',
        'glm_4_plus',
        'gpt_4o',
        'gpt_4o_mini',
        'gpt_4o_mini_cot',
        'deepseek_coder',
        'deepseek_chat',
        'qwen25_32b_int4',
        'qwen25_7b_instruct',
        'qwen25_72b_instruct',
        'qwq_32b_preview',
        'qwen25_math_7b_instruct',
        'llama31_8b_instruct',
        'llama31_70b_instruct',
        'llama31_405b_instruct',
        'mixtral_8x7b_instruct',
        'mistral_7b_instruct_v02',
        'ministral_8b_instruct_2410',
        'gemini15_flash',
    ]
    
    print(a)
    a = a 
    b = - (1 - a) 

    final_performance = []
    final_cost = []
    row_lookup = test_data.drop_duplicates(["question", "llm"]).set_index(["question", "llm"], drop=False)
    llm_vector_batch = np.array([llm_embeddings[llm_id_map[llm_name]] for llm_name in llms])
    llm_costs = np.array([config[llm_name]["output_cost"] * 1e5 for llm_name in llms])

    cdm = None
    if router in {"mirt", "nirt"}:
        if emb_name == "open":
            query_dim = 1536
            llm_dim = 1536
        elif emb_name == "zhipu":
            query_dim = 512
            llm_dim = 512
        elif emb_name == "bge":
            query_dim = 1024
            llm_dim = 1024
        elif emb_name == "bert":
            query_dim = 768
            llm_dim = 768
        knowledge_n = 25
        if router == "nirt":
            cdm = NIRT.NIRT(llm_dim, query_dim, knowledge_n)
            cdm.load(f"nirt_{emb_name}.snapshot")
        else:
            cdm = MIRT.MIRT(llm_dim, query_dim, knowledge_n)
            cdm.load(f"mirt_{emb_name}.snapshot")

    unique_questions = test_data['question'].unique()
    # print(len(unique_questions))

    for question in unique_questions:
        if router == "large":
            llm_name = "gpt_4o"
            best_row = row_lookup.loc[(question, llm_name)]
            final_performance.append(best_row['performance'])
            final_cost.append(best_row['input_tokens'] * config[best_row["llm"]]["input_cost"] + best_row['output_tokens'] * config[best_row["llm"]]["output_cost"])
        elif router == "small":
            llm_name = "ministral_8b_instruct_2410"
            best_row = row_lookup.loc[(question, llm_name)]
            final_performance.append(best_row['performance'])
            final_cost.append(best_row['input_tokens'] * config[best_row["llm"]]["input_cost"] + best_row['output_tokens'] * config[best_row["llm"]]["output_cost"])
        else:
            query_id = query_id_map[question]
            query_vector = np.array(query_embeddings[query_id])
            cold_vector = np.array(cold_embeddings.get(query_id, np.zeros_like(query_vector)))
            query_vector = (1 - lamda) * query_vector + lamda * cold_vector
            query_batch = np.repeat(query_vector[None, :], len(llms), axis=0)

            if router == "nirt":
                relevance_vector = np.array(relevance_embeddings.get(query_id, np.ones(25)))
                relevance_batch = np.repeat(relevance_vector[None, :], len(llms), axis=0)
                performance_pred = cdm.generate(
                    torch.tensor(llm_vector_batch, dtype=torch.float32),
                    torch.tensor(query_batch, dtype=torch.float32),
                    torch.tensor(relevance_batch, dtype=torch.float32),
                    device=device,
                )
            elif router == "mirt":
                performance_pred = cdm.generate(
                    torch.tensor(llm_vector_batch, dtype=torch.float32),
                    torch.tensor(query_batch, dtype=torch.float32),
                    device=device,
                )
            else:
                performance_pred = cdm.generate(
                    torch.tensor(llm_vector_batch, dtype=torch.float32),
                    torch.tensor(query_batch, dtype=torch.float32),
                    device=device,
                )

            scores = a * np.array(performance_pred) + b * llm_costs
            best_llm = llms[int(np.argmax(scores))]
            best_row = row_lookup.loc[(question, best_llm)]
            final_performance.append(best_row['performance'])
            final_cost.append(best_row['input_tokens'] * config[best_row["llm"]]["input_cost"] + best_row['output_tokens'] * config[best_row["llm"]]["output_cost"])

    avg_performance = np.mean(final_performance)
    total_cost = np.sum(final_cost)

    print(f"Performance: {avg_performance}")
    print(f"Total Cost: {total_cost}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", type=str, default="mirt", help="Router type (e.g., 'mirt', 'nirt', etc.)")
    parser.add_argument("--emb_name", type=str, default="open", help="Embedding name (e.g., 'open', 'bert')")
    parser.add_argument("--test_path", type=str, default="test1", help="test path")
    parser.add_argument("--a", type=float, default=0.8, help="a")
    parser.add_argument("--lamda", type=float, default=0.1, help="lamda")
    parser.add_argument("--data_dir", type=str, default=None, help="IRTNet data directory for IRTNet-format evaluation")
    parser.add_argument("--model_path", type=str, default=None, help="Router checkpoint path")
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--output_dir", type=str, default="IrtNet/outputs/original_routers")
    args = parser.parse_args()
    if args.data_dir and is_irtnet_data_dir(args.data_dir):
        main_irtnet(
            args.router,
            args.emb_name,
            args.test_path,
            args.data_dir,
            args.model_path,
            args.batch_size,
            args.output_dir,
        )
    else:
        main(args.router, args.emb_name, args.test_path, args.a, args.lamda)
