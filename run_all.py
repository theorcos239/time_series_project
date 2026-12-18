"""Полная доступная сетка: сначала план, с --execute выполняется последовательно."""
import argparse
import json
import subprocess
import sys

from settings import ROOT, DATASETS, SEEDS
from baselines import METHODS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--baselines", action="store_true")
    args = p.parse_args()
    profile = "smoke" if args.smoke else "paper"
    command = [sys.executable, str(ROOT / "experiments.py"), "grid", "--device", args.device,
               "--datasets", *args.datasets]
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=ROOT, check=True)
    jobs = json.loads((ROOT / "configs/main" / f"jobs_{profile}.json").read_text())
    print(f"План: {len(jobs)} обучений; затем NFE-кривые и генеративные метрики.", flush=True)
    if not args.execute:
        print("Для выполнения добавь --execute. --baselines добавляет 8 базовых методов.")
        return
    for command in jobs:
        folder = ROOT / command[command.index("--out") + 1]
        if not (folder / "results.json").exists():
            subprocess.run(command, cwd=ROOT, check=True)
        if not (folder / "steps.json").exists():
            subprocess.run([sys.executable, str(ROOT / "experiments.py"), "steps", str(folder),
                            "--device", args.device], check=True, cwd=ROOT)
        config = json.loads((folder / "config.json").read_text())
        if config["mode"] == "unconditional" and not (folder / "generation.json").exists():
            subprocess.run([sys.executable, str(ROOT / "experiments.py"), "generation", str(folder),
                            "--device", args.device, "--steps", "4", "16"], check=True, cwd=ROOT)
        if config["mode"] == "unconditional" and not (folder / "prior_sampling.json").exists():
            subprocess.run([sys.executable, str(ROOT / "experiments.py"), "prior-sampling", str(folder),
                            "--device", args.device], check=True, cwd=ROOT)
    if args.baselines:
        for dataset in args.datasets:
            for method in METHODS:
                for seed in ([SEEDS[0]] if args.smoke else SEEDS):
                    folder = ROOT / "runs" / profile / "baselines" / f"{dataset}_{method}_{seed}"
                    if (folder / "results.json").exists():
                        continue
                    command = [sys.executable, str(ROOT / "baselines.py"), "--dataset", dataset,
                               "--method", method, "--seed", str(seed), "--device", args.device]
                    if args.smoke:
                        command.append("--smoke")
                    subprocess.run(command, check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT / "visualize.py"), str(ROOT / "runs" / profile),
                    "--summary"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
