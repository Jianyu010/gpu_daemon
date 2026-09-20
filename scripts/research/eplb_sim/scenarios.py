"""
scenarios.py — Batch generators for simulation input scenarios.

Each scenario is an infinite iterator of batches.
A batch is a List[dict] of *sampled inference records* (see sampler.py for schema).

Scenarios
---------
StaticTopicScenario
    Always draws from a single topic's sampled records.

DynamicTopicScenario
    Cycles through two or more topics.  The active topic switches every
    `swap_interval` batches (constant frequency).  You can also supply a
    custom schedule function for non-uniform patterns.

MixedTopicScenario
    Builds each batch by sampling every prompt slot from a topic distribution.
"""
from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseScenario(ABC):
    """Abstract base class for simulation input scenarios."""

    @abstractmethod
    def batches(self, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
        """
        Infinite iterator yielding one batch (list of *batch_size* records) at a time.
        """

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# ---------------------------------------------------------------------------
# Static topic
# ---------------------------------------------------------------------------

class StaticTopicScenario(BaseScenario):
    """
    All batches are drawn from a single topic.

    Parameters
    ----------
    records : list of sampled inference records for the chosen topic
    seed    : optional random seed for reproducibility
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        topic_name: str = "unknown",
        seed: Optional[int] = 42,
    ):
        if not records:
            raise ValueError("records must not be empty")
        self.records = records
        self.topic_name = topic_name
        self._rng = random.Random(seed)

    def batches(self, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
        """Yields an infinite stream of batches sampled with replacement."""
        while True:
            yield self._rng.choices(self.records, k=batch_size)

    def __repr__(self) -> str:
        return (
            f"StaticTopicScenario(topic={self.topic_name!r}, "
            f"n_records={len(self.records)})"
        )


# ---------------------------------------------------------------------------
# Dynamic topic (constant-frequency switching)
# ---------------------------------------------------------------------------

class DynamicTopicScenario(BaseScenario):
    """
    Cycles through multiple topics, switching every `swap_interval` batches.

    Parameters
    ----------
    topic_records : dict mapping topic_name → list of sampled records
    topic_order   : sequence of topic names to cycle through (in order).
                    If None, uses sorted keys of topic_records.
    swap_interval : switch topics every N batches
    seed          : optional RNG seed
    """

    def __init__(
        self,
        topic_records: Dict[str, List[Dict[str, Any]]],
        topic_order: Optional[Sequence[str]] = None,
        swap_interval: int = 500,
        seed: Optional[int] = 42,
    ):
        if not topic_records:
            raise ValueError("topic_records must not be empty")

        self.topic_records = topic_records
        self.topic_order = list(topic_order or sorted(topic_records.keys()))
        self.swap_interval = swap_interval
        self._rng = random.Random(seed)

        # Validate
        for name in self.topic_order:
            if name not in topic_records:
                raise KeyError(f"Topic '{name}' not found in topic_records")
            if not topic_records[name]:
                raise ValueError(f"Topic '{name}' has no records")

    def batches(self, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
        """
        Yields an infinite stream of batches.  The active topic advances every
        `swap_interval` batches (cycling back to the first topic after the last).

        The iterator also yields a ``_active_topic`` key on each record for
        logging / downstream debugging.
        """
        topic_cycle_idx = 0
        batches_on_current_topic = 0

        while True:
            topic_name = self.topic_order[topic_cycle_idx % len(self.topic_order)]
            pool = self.topic_records[topic_name]

            batch = self._rng.choices(pool, k=batch_size)
            # Annotate each record with the active topic (shallow copy to avoid mutation)
            annotated = [{**r, "_active_topic": topic_name} for r in batch]
            yield annotated

            batches_on_current_topic += 1
            if batches_on_current_topic >= self.swap_interval:
                batches_on_current_topic = 0
                topic_cycle_idx += 1
                new_topic = self.topic_order[topic_cycle_idx % len(self.topic_order)]
                logger.debug(
                    "Topic switch: %s → %s",
                    topic_name,
                    new_topic,
                )

    def current_topic(self, batch_idx: int) -> str:
        """Return the active topic name for a given batch index."""
        cycle_idx = (batch_idx // self.swap_interval) % len(self.topic_order)
        return self.topic_order[cycle_idx]

    def __repr__(self) -> str:
        return (
            f"DynamicTopicScenario("
            f"topics={self.topic_order}, "
            f"swap_interval={self.swap_interval})"
        )


# ---------------------------------------------------------------------------
# Phase schedule topic scenario
# ---------------------------------------------------------------------------

class PhaseScheduleScenario(BaseScenario):
    """
    Repeats an explicit sequence of topic phases measured in whole batches.

    A schedule like ``[("coding", 3000), ("math", 3000)]`` yields 3000 coding
    batches, then 3000 math batches, then repeats from coding.
    """

    def __init__(
        self,
        topic_records: Dict[str, List[Dict[str, Any]]],
        schedule: Sequence[Tuple[str, int]],
        seed: Optional[int] = 42,
    ):
        if not topic_records:
            raise ValueError("topic_records must not be empty")
        if not schedule:
            raise ValueError("schedule must not be empty")

        self.topic_records = topic_records
        self.schedule = [(str(topic), int(n_batches)) for topic, n_batches in schedule]
        self._rng = random.Random(seed)

        for topic_name, n_batches in self.schedule:
            if topic_name not in topic_records:
                raise KeyError(f"Topic '{topic_name}' not found in topic_records")
            if not topic_records[topic_name]:
                raise ValueError(f"Topic '{topic_name}' has no records")
            if n_batches <= 0:
                raise ValueError(
                    f"Schedule segment for topic '{topic_name}' must have positive batches"
                )

    def batches(self, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
        while True:
            for topic_name, n_batches in self.schedule:
                pool = self.topic_records[topic_name]
                for _ in range(n_batches):
                    batch = self._rng.choices(pool, k=batch_size)
                    yield [{**r, "_active_topic": topic_name} for r in batch]

    def current_topic(self, batch_idx: int) -> str:
        cycle_len = sum(n_batches for _topic, n_batches in self.schedule)
        offset = batch_idx % cycle_len
        cursor = 0
        for topic_name, n_batches in self.schedule:
            cursor += n_batches
            if offset < cursor:
                return topic_name
        return self.schedule[-1][0]

    def __repr__(self) -> str:
        schedule = ",".join(f"{topic}:{n_batches}" for topic, n_batches in self.schedule)
        return f"PhaseScheduleScenario(schedule={schedule!r})"


# ---------------------------------------------------------------------------
# Mixed topic scenario
# ---------------------------------------------------------------------------

class MixedTopicScenario(BaseScenario):
    """
    Samples each prompt slot independently from a fixed topic distribution.

    A mix like ``[("coding", 0.2), ("math", 0.8)]`` yields batches that average
    20% coding records and 80% math records.
    """

    def __init__(
        self,
        topic_records: Dict[str, List[Dict[str, Any]]],
        mix: Sequence[Tuple[str, float]],
        seed: Optional[int] = 42,
    ):
        if not topic_records:
            raise ValueError("topic_records must not be empty")
        if not mix:
            raise ValueError("mix must not be empty")

        self.topic_records = topic_records
        total_weight = sum(float(weight) for _topic, weight in mix)
        if total_weight <= 0:
            raise ValueError("mix weights must sum to a positive value")

        self.mix = [(str(topic), float(weight) / total_weight) for topic, weight in mix]
        self._topics = [topic for topic, _weight in self.mix]
        self._weights = [weight for _topic, weight in self.mix]
        self._rng = random.Random(seed)
        self.mix_label = "mix(" + ",".join(
            f"{topic}={weight:.3f}" for topic, weight in self.mix
        ) + ")"

        for topic_name, weight in self.mix:
            if topic_name not in topic_records:
                raise KeyError(f"Topic '{topic_name}' not found in topic_records")
            if not topic_records[topic_name]:
                raise ValueError(f"Topic '{topic_name}' has no records")
            if weight <= 0:
                raise ValueError(f"Mix weight for topic '{topic_name}' must be positive")

    def batches(self, batch_size: int) -> Iterator[List[Dict[str, Any]]]:
        while True:
            batch: List[Dict[str, Any]] = []
            chosen_topics = self._rng.choices(self._topics, weights=self._weights, k=batch_size)
            for topic_name in chosen_topics:
                record = self._rng.choice(self.topic_records[topic_name])
                batch.append({
                    **record,
                    "_active_topic": topic_name,
                    "_batch_mix": self.mix_label,
                })
            yield batch

    def __repr__(self) -> str:
        return f"MixedTopicScenario({self.mix_label})"


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_static_scenario(
    sampled_data: Dict[str, List[Dict[str, Any]]],
    topic: str,
    seed: int = 42,
) -> StaticTopicScenario:
    """Convenience constructor — looks up *topic* in *sampled_data*."""
    if topic not in sampled_data:
        available = list(sampled_data.keys())
        raise KeyError(
            f"Topic '{topic}' not found. Available topics: {available}"
        )
    return StaticTopicScenario(
        records=sampled_data[topic],
        topic_name=topic,
        seed=seed,
    )


def make_dynamic_scenario(
    sampled_data: Dict[str, List[Dict[str, Any]]],
    topics: List[str],
    swap_interval: int = 500,
    seed: int = 42,
) -> DynamicTopicScenario:
    """Convenience constructor — validates topics and wraps sampled_data."""
    subset = {}
    for t in topics:
        if t not in sampled_data:
            available = list(sampled_data.keys())
            raise KeyError(f"Topic '{t}' not found. Available: {available}")
        subset[t] = sampled_data[t]
    return DynamicTopicScenario(
        topic_records=subset,
        topic_order=topics,
        swap_interval=swap_interval,
        seed=seed,
    )


def parse_phase_schedule(spec: str) -> List[Tuple[str, int]]:
    if not spec:
        raise ValueError("--phase-schedule is required for phase_schedule scenario")

    schedule: List[Tuple[str, int]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Invalid phase schedule segment '{part}'. Expected '<topic>:<num_batches>'."
            )
        topic, raw_n_batches = part.split(":", 1)
        topic = topic.strip()
        raw_n_batches = raw_n_batches.strip()
        if not topic:
            raise ValueError(
                f"Invalid phase schedule segment '{part}'. Topic must not be empty."
            )
        try:
            n_batches = int(raw_n_batches)
        except ValueError as exc:
            raise ValueError(
                f"Invalid phase schedule segment '{part}'. Batch count must be an integer."
            ) from exc
        if n_batches <= 0:
            raise ValueError(
                f"Invalid phase schedule segment '{part}'. Batch count must be positive."
            )
        schedule.append((topic, n_batches))

    if not schedule:
        raise ValueError("--phase-schedule must contain at least one segment")
    return schedule


def make_phase_schedule_scenario(
    sampled_data: Dict[str, List[Dict[str, Any]]],
    schedule_spec: str,
    seed: int = 42,
) -> PhaseScheduleScenario:
    schedule = parse_phase_schedule(schedule_spec)
    subset = {}
    for topic, _n_batches in schedule:
        if topic not in sampled_data:
            available = list(sampled_data.keys())
            raise KeyError(f"Topic '{topic}' not found. Available: {available}")
        subset[topic] = sampled_data[topic]
    return PhaseScheduleScenario(topic_records=subset, schedule=schedule, seed=seed)


def parse_mix_ratio(spec: str) -> List[Tuple[str, float]]:
    if not spec:
        raise ValueError("--mix-ratio is required for mix scenario")

    mix: List[Tuple[str, float]] = []
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Invalid mix ratio segment '{part}'. Expected '<topic>:<weight>'."
            )
        topic, raw_weight = part.split(":", 1)
        topic = topic.strip()
        raw_weight = raw_weight.strip()
        if not topic:
            raise ValueError(f"Invalid mix ratio segment '{part}'. Topic must not be empty.")
        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(
                f"Invalid mix ratio segment '{part}'. Weight must be numeric."
            ) from exc
        if weight <= 0:
            raise ValueError(
                f"Invalid mix ratio segment '{part}'. Weight must be positive."
            )
        mix.append((topic, weight))

    if not mix:
        raise ValueError("--mix-ratio must contain at least one segment")
    return mix


def make_mixed_scenario(
    sampled_data: Dict[str, List[Dict[str, Any]]],
    mix_ratio_spec: str,
    seed: int = 42,
) -> MixedTopicScenario:
    mix = parse_mix_ratio(mix_ratio_spec)
    subset = {}
    for topic, _weight in mix:
        if topic not in sampled_data:
            available = list(sampled_data.keys())
            raise KeyError(f"Topic '{topic}' not found. Available: {available}")
        subset[topic] = sampled_data[topic]
    return MixedTopicScenario(topic_records=subset, mix=mix, seed=seed)
