"""Download the LoRA adapter that a training run logged to MLflow.

The deployment workflow tries the DVC remote first. When that is unavailable,
which has happened when DagsHub's S3 endpoint returns a 500, this is the
second route to the same files: training calls mlflow.log_artifacts on the
adapter directory, so every finished run carries its own copy.

The run id comes from ADAPTER_RUN_ID when it is set, otherwise the most
recent finished run in the experiment that has an adapter attached. Failing
to find one is not an error here, the caller decides what to do about it.
"""

import os
import shutil
import sys

import mlflow

from mlflow.tracking import MlflowClient


TARGET = "artifacts/adapter"
EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "nastaliq-ops")


def candidate_run_ids(client):
    """Explicit run id first, then recent runs, newest first."""
    found = []

    explicit = os.environ.get("ADAPTER_RUN_ID", "").strip()
    if explicit != "":
        found.append(explicit)

    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return found

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=25,
    )

    index = 0
    while index < len(runs):
        run_id = runs[index].info.run_id
        if run_id not in found:
            found.append(run_id)
        index = index + 1

    return found


def try_download(run_id):
    try:
        local = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="adapter"
        )
    except Exception as error:
        print("run " + run_id + ": " + str(error))
        return False

    names = os.listdir(local)
    if len(names) == 0:
        print("run " + run_id + ": the adapter directory is empty")
        return False

    if os.path.exists(TARGET):
        shutil.rmtree(TARGET)
    shutil.copytree(local, TARGET)
    print("adapter restored from mlflow run " + run_id)
    return True


def main():
    client = MlflowClient()
    run_ids = candidate_run_ids(client)

    if len(run_ids) == 0:
        print("no runs to try")
        sys.exit(0)

    index = 0
    while index < len(run_ids):
        if try_download(run_ids[index]):
            sys.exit(0)
        index = index + 1

    print("none of the runs had an adapter artifact")
    sys.exit(0)


if __name__ == "__main__":
    main()
