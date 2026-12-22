import time
import json
import numpy as np
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from datasets import Dataset

# 1. Evaluation dataset (ground truth)
eval_data = [
    {
        "question": "What is the refund policy?",
        "ground_truth": "Customers can get refunds within 30 days of purchase.",
        "contexts": ["Customers can request a full refund within 30 days of purchase."],
    },
    # Add 20-50 more evaluation samples here
]

# 2. Your RAG pipeline function (replace dummy logic with your actual RAG pipeline)
def run_pipeline(eval_data, cfg):
    answers = ["You can get a refund within 30 days."] * len(eval_data)
    contexts = [d["contexts"] for d in eval_data]
    latencies = [0.5] * len(eval_data)
    tokens = [100] * len(eval_data)
    return answers, contexts, latencies, tokens

# 3. Configuration sweep
configs = [
    {"chunk_size": 256, "top_k": 3, "rerank": False},
    {"chunk_size": 512, "top_k": 5, "rerank": False},
    {"chunk_size": 512, "top_k": 5, "rerank": True},
    {"chunk_size": 1024, "top_k": 10, "rerank": False},
]

results = []
for cfg in configs:
    answers, contexts, latencies, tokens = run_pipeline(eval_data, cfg)

    # Compute RAGAS metrics
    ds = Dataset.from_dict({
        "question": [d["question"] for d in eval_data],
        "answer": answers,
        "contexts": contexts,
        "ground_truth": [d["ground_truth"] for d in eval_data],
    })

    scores = evaluate(
        ds,
        metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    )

    results.append({
        "config": cfg,
        "context_precision": scores["context_precision"],
        "context_recall": scores["context_recall"],
        "faithfulness": scores["faithfulness"],
        "answer_relevancy": scores["answer_relevancy"],
        "latency_p50": float(np.percentile(latencies, 50)),
        "latency_p95": float(np.percentile(latencies, 95)),
        "total_tokens": sum(tokens),
    })

# 4. Output comparison table
for r in results:
    print(json.dumps(r, indent=2))
