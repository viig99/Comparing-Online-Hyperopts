from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

from evals.halving import RESOURCES


LABELS = {
    "uniform": "Uniform random",
    "round-robin": "Round robin",
    "ucb1": "UCB1",
    "thompson": "Thompson",
    "top-two": "Top-two Thompson",
    "factorized": "Factorized Thompson",
    "population": "Population search",
    "asha": "ASHA",
    "sync-halving": "Synchronous halving",
    "random-full": "Random full-budget",
}

COLORS = {
    "uniform": "#697386",
    "round-robin": "#463e51",
    "ucb1": "#0072b2",
    "thompson": "#d55e00",
    "top-two": "#aa3674",
    "factorized": "#007d5c",
    "population": "#916114",
    "asha": "#6452b9",
    "sync-halving": "#0072b2",
    "random-full": "#697386",
}

THEME = {
    "figure.facecolor": "#f7f9fc",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#d8e0eb",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "text.color": "#17223a",
    "axes.labelcolor": "#354862",
    "xtick.color": "#354862",
    "ytick.color": "#354862",
    "font.size": 10,
}


def _plot_panel(axis, groups, heading, measure, *, percent=False, spread=False):
    budgets = sorted({budget for by_budget in groups.values() for budget in by_budget})
    for marker, (policy, by_budget) in zip("os^DvpPXh*<", groups.items()):
        series = []
        for budget in budgets:
            values = [measure(row) for row in by_budget[budget]]
            observed = [float(value) for value in values if value is not None]
            center = np.mean(observed) if observed else np.nan
            bounds = np.percentile(observed, [25, 75]) if spread and observed else (np.nan, np.nan)
            series.append((center, *bounds))
        average, lower, upper = np.array(series).T
        baseline = policy in {"uniform", "round-robin", "random-full"}
        axis.plot(
            budgets, average, color=COLORS[policy], label=LABELS[policy], marker=marker,
            linestyle="--" if baseline else "-", linewidth=1.7, markersize=4,
        )
        if spread and any(len(rows) > 1 for rows in by_budget.values()):
            axis.fill_between(budgets, lower, upper, color=COLORS[policy], alpha=0.08, linewidth=0)

    axis.set_title(heading, loc="left", pad=9)
    axis.grid(axis="y", color="#e6ebf2", linewidth=0.75)
    axis.set_axisbelow(True)
    axis.set_xscale("log")
    if len(budgets) <= 6:
        axis.set_xticks(budgets, [f"{budget:,}" for budget in budgets])
        axis.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    else:
        axis.xaxis.set_major_formatter(ScalarFormatter())
    if percent:
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.set_ylim(-0.025, 1.035)
    else:
        axis.set_ylim(bottom=0)


def _figure(groups, panels, *, title, subtitle, x_label, path):
    with plt.rc_context(THEME):
        columns = 2
        rows = (len(panels) + columns - 1) // columns
        figure, axes = plt.subplots(
            rows, columns, squeeze=False, layout="constrained",
            figsize=(11, 3.1 * rows + 1.35),
        )
        figure.suptitle(f"{title}\n", fontsize=18, weight="bold")
        figure.text(0.5, 0.91 if rows == 1 else 0.944, subtitle, ha="center", fontsize=9, color="#354862")
        for axis, (heading, measure, options) in zip(axes.flat, panels):
            _plot_panel(axis, groups, heading, measure, **options)
            axis.set_xlabel(x_label)
        for axis in list(axes.flat)[len(panels):]:
            axis.set_visible(False)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, ncols=min(4, len(labels)), loc="outside lower center", frameon=False)
        figure.savefig(path, dpi=155)
        plt.close(figure)


def write_charts(results, output_dir, *, suite: str, epsilon: float, timing: bool, image_format: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in results:
        scenarios[row["scenario"]][row["policy"]][row["budget"]].append(row)

    paths = []
    for scenario, groups in scenarios.items():
        label = scenario.replace("-", " ").capitalize()
        first_policy = next(iter(groups.values()))
        repeats = len(next(iter(first_policy.values())))
        path = output_dir / f"{suite}-{scenario}.{image_format}"
        if suite == "halving":
            panels = [
                ("Final-fidelity simple regret ↓", lambda row: row["simple_regret"], {"spread": True}),
                ("Simulated elapsed time ↓", lambda row: row["elapsed"], {"spread": True}),
                ("Resource used", lambda row: row["resource_used"], {}),
                ("Recommendations at full fidelity ↑",
                 lambda row: row["recommendation_resource"] == RESOURCES[-1], {"percent": True}),
            ]
            _figure(
                groups, panels, title=f"Resource allocation · {label}",
                subtitle=f"{repeats} paired replicates · Shading shows the middle 50% · Regret starts at first recommendation",
                x_label="Resource budget (units)", path=path,
            )
        else:
            panels = [
                ("Recommended arm gap ↓", lambda row: row["simple_regret"], {"spread": True}),
                ("Cumulative pseudo-regret ↓", lambda row: row["cumulative_pseudo_regret"], {"spread": True}),
                (f"Recommendations within {epsilon:g} of optimal ↑",
                 lambda row: row["within_epsilon"], {"percent": True}),
                ("Distinct arms sampled", lambda row: row["arms_observed"], {}),
            ]
            _figure(
                groups, panels, title=f"Online reward · {label}",
                subtitle=f"{repeats} paired replicates · Shading shows the middle 50% · Reward is reciprocal click rank",
                x_label="Impressions", path=path,
            )
        paths.append(path)
        if timing and suite == "bandit":
            latency_path = output_dir / f"{suite}-{scenario}-latency.{image_format}"
            _figure(
                groups,
                [
                    ("Sample latency p95 (µs) ↓", lambda row: row["sample_us_p50_p95_p99"][1], {"spread": True}),
                    ("Update latency p95 (µs) ↓", lambda row: row["update_us_p50_p95_p99"][1], {"spread": True}),
                ],
                title=f"Optimizer latency · {label}",
                subtitle=f"{repeats} paired replicates · Shading shows the middle 50% of replicate p95 values",
                x_label="Impressions", path=latency_path,
            )
            paths.append(latency_path)
    return paths
