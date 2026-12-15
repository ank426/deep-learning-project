# Run the planner for each cost / horizon and append the results to
# <results dir>/eval/<repr>.jsonl.
#   uv run python scripts/evaluate.py --repr r0 --metric angle --costs A A_sum A_min B
#   uv run python scripts/evaluate.py --repr r2 --costs A A_min B C --episodes 3
#   uv run python scripts/evaluate.py --env mountaincar --repr r2 --costs A A_min B --episodes 3

import argparse
import json
from pathlib import Path

import torch

from proj.evaluation import COSTS, evaluate, starts
from proj.representations import REPRESENTATIONS, make_representation
from proj.tasks import TASKS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=list(TASKS), default="pendulum")
    p.add_argument("--repr", choices=list(REPRESENTATIONS), required=True)
    p.add_argument("--ckpt", type=Path, help="world model checkpoint, defaults to <repr>.pt")
    p.add_argument("--costs", nargs="+", choices=list(COSTS), default=["A", "A_min", "B", "C"])
    p.add_argument("--horizons", nargs="+", type=int, default=[25])
    p.add_argument("--starts", nargs="+", help="defaults to hanging / valley")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--metric", help="goal metric for the A costs")
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)  # everything is small, more threads just slows it down

    rep = make_representation(args.repr, args.ckpt, args.env)
    args.starts = args.starts or [rep.task.default_start]
    if bad := set(args.starts) - set(starts(rep.task)):
        p.error(f"unknown starts {sorted(bad)} for {rep.task.name}, options: {starts(rep.task)}")
    out = args.out or rep.task.results_dir / "eval" / f"{args.repr}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    for cost in args.costs:
        for h in args.horizons:
            for start in args.starts:
                row = evaluate(rep, cost, h, start, args.episodes, args.metric)
                row |= {"repr": args.repr, "env": rep.task.name, "tag": args.tag}
                key = rep.task.progress_key
                print(
                    f"{args.repr} cost={cost:<5} H={h:<3} start={start:<8} "
                    f"metric={row['metric'] or '-':<11} success={row['success_rate']:.2f} "
                    f"return={row['return_mean']:8.1f} ± {row['return_std']:6.1f} "
                    f"{key}={row[key + '_mean']:+.2f} step={row['step_ms_mean']:.1f}ms",
                    flush=True,
                )
                with out.open("a") as f:
                    f.write(json.dumps(row) + "\n")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
