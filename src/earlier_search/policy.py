"""Compact recurrent angle selector and evolutionary genome operations."""

from __future__ import annotations

import numpy as np


ACTIONS = np.asarray([10, 15, 20, 25, 30, 35, 40, 45, 50], dtype=np.int16)
OBSERVATION_SIZE = 13
HIDDEN_SIZE = 16

SHAPES = (
    (HIDDEN_SIZE, OBSERVATION_SIZE),
    (HIDDEN_SIZE, HIDDEN_SIZE),
    (HIDDEN_SIZE,),
    (len(ACTIONS), HIDDEN_SIZE),
    (len(ACTIONS),),
)
PARAMETER_COUNT = sum(int(np.prod(shape)) for shape in SHAPES)


def unpack_genome(genome):
    genome = np.asarray(genome, dtype=np.float32)
    if genome.shape != (PARAMETER_COUNT,):
        raise ValueError(f"expected genome shape {(PARAMETER_COUNT,)}, got {genome.shape}")
    parts = []
    offset = 0
    for shape in SHAPES:
        size = int(np.prod(shape))
        parts.append(genome[offset : offset + size].reshape(shape))
        offset += size
    return parts


def constant_action_genome(angle):
    if angle not in ACTIONS:
        raise ValueError(angle)
    genome = np.zeros(PARAMETER_COUNT, dtype=np.float32)
    *_, output_bias = unpack_genome(genome)
    output_bias[int(np.where(ACTIONS == angle)[0][0])] = 1.0
    return genome


class RecurrentPolicy:
    """One tanh recurrent layer; memory advances once per recovery pivot."""

    def __init__(self, genome):
        self.w_input, self.w_memory, self.b_memory, self.w_output, self.b_output = unpack_genome(genome)
        self.hidden = np.zeros(HIDDEN_SIZE, dtype=np.float32)

    def choose(self, observation):
        observation = np.asarray(observation, dtype=np.float32)
        if observation.shape != (OBSERVATION_SIZE,):
            raise ValueError(observation.shape)
        self.hidden = np.tanh(
            self.w_input @ observation + self.w_memory @ self.hidden + self.b_memory
        )
        logits = self.w_output @ self.hidden + self.b_output
        return int(ACTIONS[int(np.argmax(logits))])


class ConstantSelector:
    def __init__(self, angle=30):
        self.angle = int(angle)

    def choose(self, observation):
        return self.angle


class ScheduledSelector:
    """Use one requested angle at one pivot, with 30 degrees everywhere else."""

    def __init__(self, pivot_index, angle):
        self.pivot_index = int(pivot_index)
        self.angle = int(angle)
        self.current = 0

    def choose(self, observation):
        chosen = self.angle if self.current == self.pivot_index else 30
        self.current += 1
        return chosen


def initial_population(seed, population_size=64):
    """Include fixed-angle probes and cautious recurrent variants around 30 degrees."""
    if population_size < len(ACTIONS) + 1:
        raise ValueError("population is too small for required fixed-angle seeds")
    rng = np.random.default_rng(seed)
    baseline = constant_action_genome(30)
    population = [baseline.copy()]
    population.extend(constant_action_genome(int(angle)) for angle in ACTIONS if angle != 30)
    population.append(baseline.copy())
    while len(population) < population_size:
        candidate = baseline.copy()
        candidate += rng.normal(0, 0.16, PARAMETER_COUNT).astype(np.float32)
        population.append(candidate)
    return np.stack(population[:population_size])


def next_population(population, ranking, rng, parent_count, sigma):
    """Keep eight parents, preserve all-30 exactly, and mutate children."""
    baseline = constant_action_genome(30)
    parent_indices = list(ranking[:parent_count])
    parents = population[parent_indices].copy()
    result = [baseline]
    result.extend(parent.copy() for parent in parents)
    while len(result) < len(population):
        parent = parents[int(rng.integers(0, len(parents)))]
        child = parent + rng.normal(0, sigma, PARAMETER_COUNT).astype(np.float32)
        if rng.random() < 0.15:
            # An occasional larger output-layer change helps escape an all-30 plateau.
            parts = unpack_genome(child)
            parts[-1][:] += rng.normal(0, sigma * 2.0, len(ACTIONS)).astype(np.float32)
        result.append(child)
    return np.stack(result[: len(population)])
