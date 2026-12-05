import argparse
import json
from pathlib import Path

import numpy as np

from evals.bandit import DEFAULT_POLICIES, POLICIES, SCENARIOS, run_bandits
from evals.halving import CURVE_SCENARIOS, DEFAULT_RESOURCE_POLICIES, RESOURCE_POLICIES, run_halving


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run seeded optimizer evaluations and generate comparison charts.")
    parser.add_argument("suite", nargs="?", choices=("bandit", "halving"), default="bandit")
    parser.add_argument("--scenario", action="append", help="Repeat to select multiple scenarios")
    parser.add_argument("--policy", action="append", help="Repeat to select multiple policies")
    parser.add_argument("--budgets", nargs="+", type=int)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=0.005, help="Near-optimal reward gap for bandits")
    parser.add_argument("--workers", type=int, default=4, help="Simulated workers for halving")
    parser.add_argument("--timing", action="store_true", help="Measure sample and update latency for bandits")
    parser.add_argument("--diagnostics", action="store_true", help="Write separate reward-gap and cost charts")
    parser.add_argument("--output-dir", type=Path, default=Path("eval-results"))
    parser.add_argument("--format", choices=("png", "svg"), default="png")
    parser.add_argument("--no-charts", action="store_true", help="Skip drawing charts")
    parser.add_argument("--json", type=Path, help="Write per-replicate checkpoint results to a file")
    args = parser.parse_args(argv)

    if args.repeats < 1 or args.seed < 0 or args.workers < 1 or not 0 <= args.epsilon <= 1:
        parser.error("repeats and workers must be positive, seed nonnegative, and epsilon in [0, 1]")
    if args.budgets and min(args.budgets) < 1:
        parser.error("budgets must be positive")
    if args.suite == "bandit":
        scenario_options, policy_options = SCENARIOS, POLICIES
        default_policies = DEFAULT_POLICIES
        default_budgets = (250, 1000, 2500)
    else:
        scenario_options, policy_options = CURVE_SCENARIOS, RESOURCE_POLICIES
        default_policies = DEFAULT_RESOURCE_POLICIES
        default_budgets = (64, 128, 256, 512)
        if args.timing:
            parser.error("--timing is available for bandit; halving reports simulated elapsed time")

    scenarios = list(dict.fromkeys(args.scenario or scenario_options))
    policies = list(dict.fromkeys(args.policy or default_policies))
    if any(name not in scenario_options for name in scenarios):
        parser.error(f"{args.suite} scenarios: {', '.join(scenario_options)}")
    if any(name not in policy_options for name in policies):
        parser.error(f"{args.suite} policies: {', '.join(policy_options)}")

    budgets = sorted(set(args.budgets or default_budgets))
    if args.suite == "bandit":
        results = run_bandits(
            scenarios, policies, budgets, repeats=args.repeats, seed=args.seed,
            epsilon=args.epsilon, timing=args.timing,
        )
        settings = {"epsilon": args.epsilon, "timing": args.timing}
    else:
        results = run_halving(scenarios, policies, budgets, repeats=args.repeats, seed=args.seed, workers=args.workers)
        settings = {"workers": args.workers}

    print(f"Evaluated {len(policies)} policies on {len(scenarios)} scenarios with {args.repeats} paired replicates.")
    if not args.no_charts:
        from evals.charts import write_charts

        for path in write_charts(
            results, args.output_dir, suite=args.suite, timing=args.timing,
            diagnostics=args.diagnostics, image_format=args.format,
        ):
            print(f"Chart {path}")
    if args.json:
        output = {
            "suite": args.suite,
            "seed": args.seed,
            "repeats": args.repeats,
            "budgets": budgets,
            "numpy_version": np.__version__,
            **settings,
            "results": results,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"Results {args.json}")


if __name__ == "__main__":
    main()
