from collections import defaultdict

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np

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
    "asha-longer": "ASHA, longer rounds",
    "asha-thompson": "ASHA + Thompson",
    "asha-resume": "ASHA + resume",
    "sync-halving-resume": "Sync halving + resume",
}

SCENARIO_LABELS = {
    "stationary": "One clearly better arm",
    "sparse-near-tie": "Rare clicks and two nearly tied arms",
    "additive": "Additive rewards",
    "interaction": "Interacting parameters",
    "predictive": "Early results predict the winner",
    "late-winner": "The winner starts weak",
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
    "asha-longer": "#0072b2",
    "asha-thompson": "#007d5c",
    "asha-resume": "#007d5c",
    "sync-halving-resume": "#bd572d",
}

MARKERS = dict(zip(LABELS, "os^DvpPXh*<8dh", strict=True))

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
    for policy, by_budget in groups.items():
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
            budgets, average, color=COLORS[policy], label=LABELS[policy], marker=MARKERS[policy],
            linestyle="--" if baseline else "-", linewidth=2, markersize=5,
        )
        if spread and any(len(rows) > 1 for rows in by_budget.values()):
            axis.fill_between(budgets, lower, upper, color=COLORS[policy], alpha=0.08, linewidth=0)

    if heading:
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


def _best_arm_figure(groups, *, label, unit, x_label, path):
    final_budget = max(next(iter(groups.values())))
    outcomes = {
        policy: (sum(row["best"] for row in checkpoints[final_budget]), len(checkpoints[final_budget]))
        for policy, checkpoints in groups.items()
    }
    repeats = next(iter(outcomes.values()))[1]
    with plt.rc_context(THEME):
        figure, axis = plt.subplots(figsize=(10.5, 5.35))
        figure.subplots_adjust(left=0.135, right=0.685, bottom=0.20, top=0.78)
        figure.text(0.135, 0.945, "Finding the best arm", fontsize=23, weight="bold", va="top")
        figure.text(0.135, 0.84, f"{label}  ·  {repeats} runs per algorithm", fontsize=12)
        _plot_panel(axis, groups, None, lambda row: row["best"], percent=True)
        axis.set_yticks(np.linspace(0, 1, 5))
        axis.set_ylabel("Runs recommending the true best arm", labelpad=10)
        axis.set_xlabel(x_label)

        lines = dict(zip(groups, axis.get_lines(), strict=True))
        ordered = sorted(outcomes, key=lambda policy: (-outcomes[policy][0] / outcomes[policy][1], LABELS[policy]))
        labels = [f"{LABELS[policy]}  ·  {outcomes[policy][0]}/{outcomes[policy][1]}" for policy in ordered]
        legend = axis.legend(
            [lines[policy] for policy in ordered], labels,
            title=f"Correct picks at {final_budget:,} {unit}", loc="upper left",
            bbox_to_anchor=(1.04, 1), frameon=False, labelspacing=0.75, borderaxespad=0,
        )
        legend.get_title().set_weight("bold")
        figure.text(0.135, 0.065, "Higher is better. At the same success rate, farther left needs a smaller budget.",
                    color="#354862", fontsize=10)
        figure.savefig(path, dpi=155)
        plt.close(figure)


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


def write_charts(results, output_dir, *, suite: str, timing: bool, diagnostics: bool, image_format: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in results:
        scenarios[row["scenario"]][row["policy"]][row["budget"]].append(row)

    paths = []
    for scenario, groups in scenarios.items():
        label = SCENARIO_LABELS[scenario]
        first_policy = next(iter(groups.values()))
        repeats = len(next(iter(first_policy.values())))
        path = output_dir / f"{suite}-{scenario}.{image_format}"
        resource_suite = suite == "halving"
        _best_arm_figure(
            groups,
            label=label,
            unit="resource units" if resource_suite else "samples",
            x_label="Training budget per run (resource units)" if resource_suite else "Samples collected per run",
            path=path,
        )
        paths.append(path)
        if diagnostics:
            diagnostic_path = output_dir / f"{suite}-{scenario}-diagnostics.{image_format}"
            if resource_suite:
                panels = [
                    ("Reward gap at full fidelity", lambda row: row["simple_regret"], {"spread": True}),
                    ("Simulated elapsed time", lambda row: row["elapsed"], {"spread": True}),
                ]
            else:
                panels = [
                    ("Recommended arm reward gap", lambda row: row["simple_regret"], {"spread": True}),
                    ("Reward lost while testing", lambda row: row["cumulative_pseudo_regret"], {"spread": True}),
                ]
            _figure(
                groups, panels, title=f"Diagnostics · {label}",
                subtitle=f"{repeats} runs per algorithm · Shading shows the middle 50% of runs",
                x_label="Resource units" if resource_suite else "Samples", path=diagnostic_path,
            )
            paths.append(diagnostic_path)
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
                x_label="Samples", path=latency_path,
            )
            paths.append(latency_path)
    return paths
