import mlflow

EXPERIMENT_NAME = "catalograg-retrieval"


def log_run(config: dict, metrics: dict, experiment_name: str = EXPERIMENT_NAME) -> None:
    """One run = one logged config + metrics, per the run schema in Section 15
    of the design doc (corpus_version, chunking, retriever, embedding_model,
    index_type, candidate_k, reranker, final_k, qa_dataset_version, random_seed)."""
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=config.get("run_name")):
        for key, value in config.items():
            if key != "run_name":
                mlflow.log_param(key, value)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                # MLflow metric names may not contain "@" (e.g. "recall@5").
                mlflow.log_metric(key.replace("@", "_at_"), value)
