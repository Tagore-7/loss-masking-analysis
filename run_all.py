import argparse
import time
import config
from train import train


def run_all(experiments=None, maskings=None, models=None, device=config.DEVICE):
    if experiments is None:
        experiments = ["backdoor", "memorization"]
    if maskings is None:
        maskings = ["none", "loss_mask"]
    if models is None:
        models = ["small", "medium", "large"]

    runs = []
    for exp in experiments:
        for mask in maskings:
            for size in models:
                runs.append((exp, mask, size))

    print(f"queued {len(runs)} training runs on {device}:")
    for exp, mask, size in runs:
        print(f"  {exp} / {mask} / {size}")
    print()

    results = {}
    t_start = time.time()

    for i, (exp, mask, size) in enumerate(runs):
        run_name = f"{exp}_{mask}_{size}"
        print(f"\n[{i+1}/{len(runs)}] starting {run_name}")
        t0 = time.time()

        try:
            train(exp, mask, size, device)
            dt = time.time() - t0
            results[run_name] = {"status": "ok", "time": dt}
            print(f"  finished in {dt/60:.1f} min")
        except Exception as e:
            dt = time.time() - t0
            results[run_name] = {"status": "failed", "error": str(e), "time": dt}
            print(f"  FAILED after {dt/60:.1f} min: {e}")

    total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"all runs complete in {total/60:.1f} min")
    print(f"{'='*60}")
    for name, r in results.items():
        status = r["status"]
        t = r["time"] / 60
        print(f"  {name:40s} {status:8s} {t:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default=None,
                        choices=["backdoor", "memorization"])
    parser.add_argument("--masking", type=str, default=None,
                        choices=["none", "loss_mask"])
    parser.add_argument("--model", type=str, default=None,
                        choices=["small", "medium", "large"])
    parser.add_argument("--device", type=str, default=config.DEVICE)
    args = parser.parse_args()

    experiments = [args.experiment] if args.experiment else None
    maskings = [args.masking] if args.masking else None
    models = [args.model] if args.model else None

    run_all(experiments, maskings, models, args.device)
