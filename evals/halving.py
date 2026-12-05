from collections import deque
from heapq import heappop, heappush

import numpy as np

from algos.rasha import LevelPromoter


CURVE_SCENARIOS = ("predictive", "late-winner")
DEFAULT_RESOURCE_POLICIES = ("asha", "sync-halving", "random-full")
RESOURCE_POLICIES = (*DEFAULT_RESOURCE_POLICIES, "asha-resume", "sync-halving-resume")
RESOURCES = (2, 8, 32)
REDUCTION_FACTOR = 4
NUM_ARMS = 32


def make_curves(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    final = rng.uniform(0.35, 0.85, NUM_ARMS)
    winner = int(rng.integers(NUM_ARMS))
    final[winner] = 0.96
    early = 0.8 * final
    if name == "late-winner":
        early[winner] = 0.10
    progress = np.linspace(0, 1, RESOURCES[-1]) ** 2
    scores = early[:, None] + (final - early)[:, None] * progress
    scores[:, :-1] += rng.normal(0, 0.015, size=scores[:, :-1].shape)
    return scores, rng.uniform(0.7, 1.3, NUM_ARMS)


class SynchronousSchedule:
    """Run all arms in a rung before selecting the next set of arms."""

    def __init__(self, order, resources):
        self.resources = deque(resources)
        self.ready = deque(order)
        self.counts = np.zeros(len(order), dtype=int)
        self.remaining = len(order)
        self.scores = {}
        self.incumbent = (None, 0)

    def sample(self) -> int | None:
        return self.ready.popleft() if self.ready else None

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        target = self.resources[0]
        if self.counts[arm] < target:
            self.ready.appendleft(arm)
            return

        self.scores[arm] = reward
        best = max(self.scores, key=lambda candidate: (self.scores[candidate], -candidate))
        self.incumbent = (best, target)
        if len(self.scores) == self.remaining:
            self.resources.popleft()
            if self.resources:
                ranked = sorted(self.scores, key=lambda candidate: (-self.scores[candidate], candidate))
                self.remaining = max(1, len(ranked) // REDUCTION_FACTOR)
                self.ready.extend(ranked[:self.remaining])
                self.scores.clear()

    def recommendation(self) -> tuple[int | None, int]:
        return self.incumbent


class ResumePrunedSchedule:
    """Use resource left after halving to resume pruned trials to full fidelity."""

    def __init__(self, schedule: LevelPromoter | SynchronousSchedule, order: list[int], full_resource: int):
        self.schedule = schedule
        self.order = order
        self.full_resource = full_resource
        self.completed = [0] * len(order)
        self.pending: set[int] = set()
        self.ready: deque[int] | None = None
        self.best_full: tuple[float, int] | None = None

    def sample(self) -> int | None:
        if self.ready is None:
            arm = self.schedule.sample()
            if arm is not None:
                self.pending.add(arm)
                return arm
            if self.pending:
                return None
            self.ready = deque(arm for arm in self.order if self.completed[arm] < self.full_resource)

        if not self.ready:
            return None
        arm = self.ready.popleft()
        self.pending.add(arm)
        return arm

    def update(self, arm: int, reward: float) -> None:
        self.pending.remove(arm)
        self.completed[arm] += 1
        if self.ready is None:
            self.schedule.update(arm, reward)
        elif self.completed[arm] < self.full_resource:
            self.ready.appendleft(arm)

        if self.completed[arm] == self.full_resource:
            result = (reward, -arm)
            if self.best_full is None or result > self.best_full:
                self.best_full = result

    def recommendation(self) -> tuple[int | None, int]:
        if self.best_full is not None:
            return -self.best_full[1], self.full_resource
        return self.schedule.recommendation()


def evaluate_schedule(schedule, scores, durations, budgets, workers: int) -> list[dict]:
    """Run a discrete-event simulation with a shared, cumulative resource budget."""
    checkpoints = iter(budgets)
    checkpoint = next(checkpoints)
    pending = []
    dispatched = 0
    completed = 0
    elapsed = 0.0
    resources = np.zeros(len(scores), dtype=int)
    results = []

    def snapshot(budget: int) -> dict:
        recommendation, fidelity = schedule.recommendation()
        regret = None
        if recommendation is not None:
            regret = float(max(scores[:, -1]) - scores[recommendation, -1])
        return {
            "budget": budget, "resource_used": completed, "elapsed": float(elapsed),
            "recommendation": recommendation, "recommendation_resource": int(fidelity),
            "simple_regret": regret, "best": regret is not None and regret <= 1e-12,
        }

    while completed < budgets[-1]:
        while len(pending) < workers and dispatched < budgets[-1]:
            arm = schedule.sample()
            if arm is None:
                break
            resources[arm] += 1
            dispatched += 1
            heappush(pending, (elapsed + durations[arm], dispatched, arm))
        if not pending:
            break

        elapsed, _, arm = heappop(pending)
        schedule.update(arm, scores[arm, resources[arm] - 1])
        completed += 1
        if completed == checkpoint:
            results.append(snapshot(checkpoint))
            checkpoint = next(checkpoints, None)

    if checkpoint is not None:
        results.append(snapshot(checkpoint))
        results.extend(snapshot(budget) for budget in checkpoints)
    return results


def run_halving(scenarios, policies, budgets, *, seed: int, repeats: int, workers: int) -> list[dict]:
    results = []
    for name in scenarios:
        for replicate in range(repeats):
            instance_seed, order_seed, resume_seed = np.random.SeedSequence([seed, replicate]).spawn(3)
            scores, durations = make_curves(name, np.random.default_rng(instance_seed))
            for policy in policies:
                rng = np.random.default_rng(order_seed)
                if policy in ("asha", "asha-resume"):
                    schedule = LevelPromoter(
                        RESOURCES[0], RESOURCES[-1], REDUCTION_FACTOR, 0,
                        NUM_ARMS, rng=rng, score_mode="latest",
                    )
                else:
                    rungs = RESOURCES[-1:] if policy == "random-full" else RESOURCES
                    schedule = SynchronousSchedule(list(map(int, rng.permutation(NUM_ARMS))), rungs)
                if policy in ("asha-resume", "sync-halving-resume"):
                    resume_order = list(map(int, np.random.default_rng(resume_seed).permutation(NUM_ARMS)))
                    schedule = ResumePrunedSchedule(schedule, resume_order, RESOURCES[-1])
                rows = evaluate_schedule(schedule, scores, durations, budgets, workers)
                results.extend(
                    {"scenario": name, "policy": policy, "replicate": replicate, **row}
                    for row in rows
                )
    return results
