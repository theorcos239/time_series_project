"""Очередь 8 × (2 TSFlow + 8 бейзлайнов), общий контекст, отчёт только по test."""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import threading

import torch
from filelock import FileLock

from settings import ROOT, DATASETS, comparison_config
from train import train, write_json
from comparison_plots import LABELS, build_report

RUNS = ROOT / "runs/comparison"
CONFIGS = ROOT / "configs/comparison"
RESULTS = ROOT / "results/comparison"


def plan(device="mps"):
    CONFIGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = []
    # Сначала обе исследуемые сети на каждом датасете, затем бейзлайны.
    for methods in [["tsflow", "tsflow_rollout3"], [m for m in LABELS if not m.startswith("tsflow")]]:
        for dataset in DATASETS:
            for method in methods:
                config = comparison_config(dataset, 3 if method == "tsflow_rollout3" else 0, device)
                path = CONFIGS / f"{dataset}_{method}.json"
                if path.exists() and json.loads(path.read_text()) != config:
                    raise ValueError(f"Конфиг уже существует и отличается: {path}")
                write_json(path, config)
                jobs.append({"dataset": dataset, "method": method, "config": str(path),
                             "folder": str(RUNS / dataset / method)})
    write_json(CONFIGS / "jobs.json", jobs)
    return jobs


def job(dataset, method):
    config = json.loads((CONFIGS / f"{dataset}_{method}.json").read_text())
    folder = RUNS / dataset / method
    torch.set_num_threads(2)
    if method.startswith("tsflow"):
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(str(folder / "run.lock")):
            if (folder / "results.json").exists():
                if json.loads((folder / "config.json").read_text()) != config:
                    raise ValueError("Сохранён другой конфиг")
                return
            train(config, folder, resume=True)
    else:
        from comparison_baselines import run_baseline
        run_baseline(config, method, folder)


def run(workers, baselines_only=False, neural_only=False, dataset=None):
    if not torch.backends.mps.is_available():
        raise RuntimeError("Запрошен Apple GPU, но MPS недоступен")
    jobs = plan()
    if baselines_only or neural_only:
        order = ["seasonal", "ets", "arima", "dlinear", "deepar", "patchtst", "wavenet", "tft"]
        if neural_only:
            order = order[3:]
        jobs = sorted((j for j in jobs if j["method"] in order),
                      key=lambda j: (order.index(j["method"]), list(DATASETS).index(j["dataset"])))
    if dataset is not None:
        jobs = [j for j in jobs if j["dataset"] == dataset]
    RUNS.mkdir(parents=True, exist_ok=True)
    queue_name = "neural_queue" if neural_only else "queue"
    if dataset is not None:
        queue_name = f"{dataset}_{queue_name}"
    queue_path = RESULTS / f"{queue_name}.json"
    with FileLock(str(RUNS / f"{queue_name}.lock"), timeout=0):
        lock = threading.Lock()
        state = {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
                 "device": "mps", "s4_complex_operations": "cpu", "workers": workers,
                 "scope": "neural" if neural_only else "baselines" if baselines_only else "all",
                 "jobs": [{**j, "state": "complete" if (Path(j["folder"]) / "results.json").exists() else "pending"}
                          for j in jobs]}
        write_json(queue_path, state)

        def execute(index):
            j = state["jobs"][index]
            if j["state"] == "complete":
                return
            folder = Path(j["folder"])
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "run.log").open("a") as log:
                process = subprocess.Popen([sys.executable, str(ROOT / "comparison.py"), "job",
                                            "--dataset", j["dataset"], "--method", j["method"]],
                                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                with lock:
                    j.update(state="running", pid=process.pid)
                    write_json(queue_path, state)
                code = process.wait()
            with lock:
                j.update(state="complete" if code == 0 else "failed", exit_code=code)
                write_json(queue_path, state)
            print(j["dataset"], j["method"], j["state"], flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(execute, i) for i in range(len(jobs))]
            for future in as_completed(futures):
                future.result()
                # Единственный процесс собирает таблицу: нет гонки между запусками.
                try:
                    build_report()
                except Exception as error:
                    print("Report error:", repr(error), flush=True)
                    write_json(RESULTS / "report_error.json", {"error": repr(error)})
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(queue_path, state)
        if any(j["state"] == "failed" for j in state["jobs"]):
            raise SystemExit(1)


def status():
    path = RESULTS / "queue.json"
    if not path.exists():
        print("Очередь ещё не запущена")
        return
    state = json.loads(path.read_text())
    counts = {}
    for j in state["jobs"]:
        counts[j["state"]] = counts.get(j["state"], 0) + 1
        if j["state"] in ["running", "failed"]:
            p = Path(j["folder"]) / "progress.json"
            print(j["dataset"], j["method"], j["state"], json.loads(p.read_text()) if p.exists() else "loading")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "job", "status", "report"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--baselines-only", action="store_true", help="Только бейзлайны, начиная с лёгких")
    p.add_argument("--neural-only", action="store_true", help="Отдельная очередь нейросетевых бейзлайнов")
    p.add_argument("--dataset", choices=DATASETS)
    p.add_argument("--method", choices=LABELS)
    args = p.parse_args()
    if args.action == "plan":
        print(f"Подготовлено {len(plan())} запусков")
    elif args.action == "run":
        if args.workers < 1:
            p.error("workers должен быть положительным")
        run(args.workers, args.baselines_only, args.neural_only, args.dataset)
    elif args.action == "job":
        if not args.dataset or not args.method:
            p.error("Для job нужны --dataset и --method")
        job(args.dataset, args.method)
    elif args.action == "report":
        build_report()
    else:
        status()
