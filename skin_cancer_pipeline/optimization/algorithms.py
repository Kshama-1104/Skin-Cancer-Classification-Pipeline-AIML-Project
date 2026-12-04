"""Standalone metaheuristic optimizers (PSO, GWO, WOA, GA, HHO) and adaptive hybrid controller."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from skin_cancer_pipeline.exceptions import OptimizationError
from skin_cancer_pipeline.optimization.enhancement import (
    EnhancementParams,
    NUM_ENHANCEMENT_DIMS,
    decode_vector,
)


SUPPORTED_ALGORITHMS: Tuple[str, ...] = (
    "pso",
    "gwo",
    "woa",
    "ga",
    "hho",
    "hybrid_sequential",
    "hybrid_adaptive",
)


@dataclass
class OptimizationRunResult:
    """Structured result recorded from executing any standalone or hybrid optimizer."""

    algorithm: str
    best_vector: List[float]
    best_params: EnhancementParams
    best_fitness: float
    initial_best_fitness: float
    convergence_history: List[float]
    iteration_traces: List[Dict[str, Any]]
    eval_count: int
    runtime_seconds: float
    seed: int
    pop_size: int
    max_iter: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "best_vector": self.best_vector,
            "best_params": self.best_params.to_dict(),
            "best_fitness": self.best_fitness,
            "initial_best_fitness": self.initial_best_fitness,
            "convergence_history": self.convergence_history,
            "iteration_traces": self.iteration_traces,
            "eval_count": self.eval_count,
            "runtime_seconds": self.runtime_seconds,
            "seed": self.seed,
            "pop_size": self.pop_size,
            "max_iter": self.max_iter,
        }

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def pso_step(
    pop: np.ndarray,
    vel: np.ndarray,
    pbest: np.ndarray,
    gbest: np.ndarray,
    rng: np.random.Generator,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Particle Swarm Optimization velocity + position update."""
    r1 = rng.random(pop.shape)
    r2 = rng.random(pop.shape)
    vel_new = (w * vel) + c1 * r1 * (pbest - pop) + c2 * r2 * (gbest.reshape(1, -1) - pop)
    return np.clip(pop + vel_new, 0.0, 1.0), vel_new


def gwo_step(
    pop: np.ndarray,
    fitness: np.ndarray,
    a: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Grey Wolf Optimizer alpha/beta/delta encirclement update."""
    n, d = pop.shape
    order = np.argsort(-fitness)
    alpha = pop[order[0]]
    beta = pop[order[min(1, n - 1)]]
    delta = pop[order[min(2, n - 1)]]

    new_pop = np.zeros_like(pop)
    for i in range(n):
        for j in range(d):
            r1, r2 = rng.random(), rng.random()
            x1 = alpha[j] - (2.0 * a * r1 - a) * abs((2.0 * r2) * alpha[j] - pop[i, j])
            r1, r2 = rng.random(), rng.random()
            x2 = beta[j] - (2.0 * a * r1 - a) * abs((2.0 * r2) * beta[j] - pop[i, j])
            r1, r2 = rng.random(), rng.random()
            x3 = delta[j] - (2.0 * a * r1 - a) * abs((2.0 * r2) * delta[j] - pop[i, j])
            new_pop[i, j] = (x1 + x2 + x3) / 3.0
    return np.clip(new_pop, 0.0, 1.0)


def woa_step(
    pop: np.ndarray,
    best: np.ndarray,
    a: float,
    rng: np.random.Generator,
    b: float = 1.0,
) -> np.ndarray:
    """Whale Optimization Algorithm encircling & spiral bubble-net update."""
    n, _ = pop.shape
    new_pop = np.zeros_like(pop)
    for i in range(n):
        r1, r2 = rng.random(), rng.random()
        cap_a = 2.0 * a * r1 - a
        cap_c = 2.0 * r2
        p = rng.random()
        l = rng.uniform(-1.0, 1.0)
        if p < 0.5:
            if abs(cap_a) < 1.0:
                dv = np.abs(cap_c * best - pop[i])
                new_pop[i] = best - cap_a * dv
            else:
                x_rand = pop[int(rng.integers(0, n))]
                dv = np.abs(cap_c * x_rand - pop[i])
                new_pop[i] = x_rand - cap_a * dv
        else:
            dv = np.abs(best - pop[i])
            new_pop[i] = dv * np.exp(b * l) * np.cos(2.0 * np.pi * l) + best
    return np.clip(new_pop, 0.0, 1.0)


def ga_step(
    pop: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
    crossover_rate: float = 0.75,
    mutation_rate: float = 0.08,
    mutation_scale: float = 0.05,
) -> np.ndarray:
    """Genetic Algorithm elitist parent selection, single-point crossover, and Gaussian mutation."""
    n, d = pop.shape
    new_pop = np.copy(pop)
    order = np.argsort(-fitness)
    parents = pop[order[: max(2, n // 2)]]
    for i in range(0, len(parents) - 1, 2):
        if rng.random() < crossover_rate and d > 2:
            pt = int(rng.integers(1, d - 1))
            new_pop[i] = np.concatenate((parents[i][:pt], parents[i + 1][pt:]))
            new_pop[i + 1] = np.concatenate((parents[i + 1][:pt], parents[i][pt:]))
    for i in range(n):
        for j in range(d):
            if rng.random() < mutation_rate:
                new_pop[i, j] += float(rng.normal(0.0, mutation_scale))
    return np.clip(new_pop, 0.0, 1.0)


def hho_step(
    pop: np.ndarray,
    best: np.ndarray,
    iteration: int,
    max_iter: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Harris Hawks Optimization exploration and soft/hard besiege update."""
    n, d = pop.shape
    new_pop = np.copy(pop)
    e0 = 2.0 * rng.random() - 1.0
    esc = 2.0 * e0 * (1.0 - iteration / max(1, max_iter))
    for i in range(n):
        q = rng.random()
        r = rng.random()
        if abs(esc) >= 1.0:
            x_rand = pop[int(rng.integers(0, n))]
            new_pop[i] = x_rand - r * np.abs(x_rand - 2.0 * r * pop[i])
        else:
            if q >= 0.5 and abs(esc) < 0.5:
                new_pop[i] = best - esc * np.abs(best - pop[i])
            elif q >= 0.5 and abs(esc) >= 0.5:
                jump = 2.0 * (1.0 - r)
                new_pop[i] = best - esc * np.abs(jump * best - pop[i])
            elif q < 0.5 and abs(esc) >= 0.5:
                y = best - esc * np.abs(best - pop[i])
                z = y + rng.standard_normal(d) * np.abs(y - best)
                new_pop[i] = z
            else:
                y = best - esc * np.abs(best - pop[i])
                z = y + esc * rng.standard_normal(d)
                new_pop[i] = z
    return np.clip(new_pop, 0.0, 1.0)


def _eval_population(
    pop: np.ndarray,
    objective_fn: Callable[[np.ndarray], float],
) -> np.ndarray:
    return np.array([float(objective_fn(pop[i])) for i in range(pop.shape[0])], dtype=np.float64)


class AdaptiveHybridController:
    """Coordinates PSO, GWO, WOA, GA, and HHO under sequential or adaptive scheduling."""

    def __init__(
        self,
        mode: str = "adaptive",
        stagnation_patience: int = 2,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        crossover_rate: float = 0.75,
        mutation_rate: float = 0.08,
    ) -> None:
        if mode not in ("sequential", "adaptive"):
            raise OptimizationError(f"Unsupported hybrid controller mode: {mode!r}")
        self.mode = mode
        self.stagnation_patience = stagnation_patience
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate

    def run(
        self,
        objective_fn: Callable[[np.ndarray], float],
        pop_size: int = 8,
        max_iter: int = 6,
        seed: int = 42,
        initial_pop: Optional[np.ndarray] = None,
    ) -> OptimizationRunResult:
        if pop_size < 4 or max_iter < 1:
            raise OptimizationError("pop_size must be >= 4 and max_iter >= 1")
        rng = np.random.default_rng(seed)
        start = time.perf_counter()
        eval_calls = 0

        pop = (
            np.clip(np.copy(initial_pop), 0.0, 1.0)
            if initial_pop is not None
            else rng.random((pop_size, NUM_ENHANCEMENT_DIMS))
        )
        vel = np.zeros_like(pop)
        fitness = _eval_population(pop, objective_fn)
        eval_calls += pop.shape[0]

        pbest = pop.copy()
        pbest_fit = fitness.copy()
        best_idx = int(np.argmax(fitness))
        gbest = pop[best_idx].copy()
        gbest_fit = float(fitness[best_idx])
        init_best = gbest_fit
        history: List[float] = [gbest_fit]
        traces: List[Dict[str, Any]] = []
        stagnation = 0
        operator_scores = {"pso": 1.0, "gwo": 1.0, "woa": 1.0, "ga": 1.0, "hho": 1.0}

        for it in range(1, max_iter + 1):
            it_start = time.perf_counter()
            prev_best = gbest_fit
            a = 2.0 * (1.0 - it / max_iter)

            if self.mode == "sequential":
                pop, vel = pso_step(pop, vel, pbest, gbest, rng, w=self.w, c1=self.c1, c2=self.c2)
                pop = gwo_step(pop, fitness, a, rng)
                pop = woa_step(pop, gbest, a, rng)
                pop = ga_step(pop, fitness, rng, crossover_rate=self.crossover_rate, mutation_rate=self.mutation_rate)
                pop = hho_step(pop, gbest, it, max_iter, rng)
                active_schedule = ["pso", "gwo", "woa", "ga", "hho"]
                regime = "sequential"
            else:
                # Adaptive regime balances exploitation (PSO+GWO) vs stagnation-driven exploration (WOA+GA+HHO)
                if stagnation >= self.stagnation_patience:
                    regime = "exploration_boost"
                    mut_rate = min(0.25, self.mutation_rate * (1.0 + 0.5 * stagnation))
                    pop_w = woa_step(pop, gbest, max(0.5, a), rng)
                    pop_g = ga_step(pop_w, fitness, rng, crossover_rate=self.crossover_rate, mutation_rate=mut_rate, mutation_scale=0.10)
                    pop_h = hho_step(pop_g, gbest, it, max_iter, rng)
                    # Preserve elite leader in slot 0 before evaluation
                    pop_h[0] = gbest.copy()
                    pop = pop_h
                    active_schedule = ["woa", "ga_boost", "hho"]
                else:
                    regime = "balanced_hybrid"
                    pop_p, vel = pso_step(pop, vel, pbest, gbest, rng, w=self.w, c1=self.c1, c2=self.c2)
                    pop_gw = gwo_step(pop_p, fitness, a, rng)
                    pop_w = woa_step(pop_gw, gbest, a, rng)
                    pop_g = ga_step(pop_w, fitness, rng, crossover_rate=self.crossover_rate, mutation_rate=self.mutation_rate)
                    pop_h = hho_step(pop_g, gbest, it, max_iter, rng)
                    pop_h[0] = gbest.copy()
                    pop = pop_h
                    active_schedule = ["pso", "gwo", "woa", "ga", "hho"]

            fitness = _eval_population(pop, objective_fn)
            eval_calls += pop.shape[0]
            for i in range(pop.shape[0]):
                if fitness[i] > pbest_fit[i]:
                    pbest_fit[i] = fitness[i]
                    pbest[i] = pop[i].copy()
                if fitness[i] > gbest_fit:
                    gbest_fit = float(fitness[i])
                    gbest = pop[i].copy()

            delta = gbest_fit - prev_best
            if delta > 1e-6:
                stagnation = 0
                for op in active_schedule:
                    key = "ga" if op == "ga_boost" else op
                    operator_scores[key] += delta
            else:
                stagnation += 1

            history.append(gbest_fit)
            traces.append(
                {
                    "iteration": it,
                    "regime": regime,
                    "operators": active_schedule,
                    "best_fitness": gbest_fit,
                    "delta_fitness": delta,
                    "stagnation_count": stagnation,
                    "iteration_seconds": float(time.perf_counter() - it_start),
                }
            )

        runtime = float(time.perf_counter() - start)
        name = "hybrid_sequential" if self.mode == "sequential" else "hybrid_adaptive"
        return OptimizationRunResult(
            algorithm=name,
            best_vector=gbest.tolist(),
            best_params=decode_vector(gbest),
            best_fitness=gbest_fit,
            initial_best_fitness=init_best,
            convergence_history=history,
            iteration_traces=traces,
            eval_count=eval_calls,
            runtime_seconds=runtime,
            seed=seed,
            pop_size=pop_size,
            max_iter=max_iter,
        )


def run_optimizer(
    algorithm: str,
    objective_fn: Callable[[np.ndarray], float],
    pop_size: int = 8,
    max_iter: int = 6,
    seed: int = 42,
    initial_pop: Optional[np.ndarray] = None,
) -> OptimizationRunResult:
    """Execute any single metaheuristic (`pso`, `gwo`, `woa`, `ga`, `hho`) or hybrid controller."""
    algo = algorithm.strip().lower()
    if algo not in SUPPORTED_ALGORITHMS:
        raise OptimizationError(f"Unsupported algorithm={algorithm!r}; expected {SUPPORTED_ALGORITHMS}")

    if algo == "hybrid_sequential":
        return AdaptiveHybridController(mode="sequential").run(
            objective_fn=objective_fn,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            initial_pop=initial_pop,
        )
    if algo == "hybrid_adaptive":
        return AdaptiveHybridController(mode="adaptive").run(
            objective_fn=objective_fn,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            initial_pop=initial_pop,
        )

    if pop_size < 4 or max_iter < 1:
        raise OptimizationError("pop_size must be >= 4 and max_iter >= 1")
    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    pop = (
        np.clip(np.copy(initial_pop), 0.0, 1.0)
        if initial_pop is not None
        else rng.random((pop_size, NUM_ENHANCEMENT_DIMS))
    )
    vel = np.zeros_like(pop)
    fitness = _eval_population(pop, objective_fn)
    eval_calls = pop.shape[0]
    pbest = pop.copy()
    pbest_fit = fitness.copy()
    best_idx = int(np.argmax(fitness))
    gbest = pop[best_idx].copy()
    gbest_fit = float(fitness[best_idx])
    init_best = gbest_fit
    history: List[float] = [gbest_fit]
    traces: List[Dict[str, Any]] = []

    for it in range(1, max_iter + 1):
        it_start = time.perf_counter()
        prev_best = gbest_fit
        a = 2.0 * (1.0 - it / max_iter)
        if algo == "pso":
            pop, vel = pso_step(pop, vel, pbest, gbest, rng)
        elif algo == "gwo":
            pop = gwo_step(pop, fitness, a, rng)
        elif algo == "woa":
            pop = woa_step(pop, gbest, a, rng)
        elif algo == "ga":
            pop = ga_step(pop, fitness, rng)
        elif algo == "hho":
            pop = hho_step(pop, gbest, it, max_iter, rng)

        # Elitism preserves best-found candidate across iterations
        pop[0] = gbest.copy()
        fitness = _eval_population(pop, objective_fn)
        eval_calls += pop.shape[0]

        for i in range(pop.shape[0]):
            if fitness[i] > pbest_fit[i]:
                pbest_fit[i] = fitness[i]
                pbest[i] = pop[i].copy()
            if fitness[i] > gbest_fit:
                gbest_fit = float(fitness[i])
                gbest = pop[i].copy()

        history.append(gbest_fit)
        traces.append(
            {
                "iteration": it,
                "best_fitness": gbest_fit,
                "delta_fitness": gbest_fit - prev_best,
                "iteration_seconds": float(time.perf_counter() - it_start),
            }
        )

    return OptimizationRunResult(
        algorithm=algo,
        best_vector=gbest.tolist(),
        best_params=decode_vector(gbest),
        best_fitness=gbest_fit,
        initial_best_fitness=init_best,
        convergence_history=history,
        iteration_traces=traces,
        eval_count=eval_calls,
        runtime_seconds=float(time.perf_counter() - start),
        seed=seed,
        pop_size=pop_size,
        max_iter=max_iter,
    )
