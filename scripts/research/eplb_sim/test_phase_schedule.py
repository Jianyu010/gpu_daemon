from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SimConfig
from main import _select_initial_strategy_records
from scenarios import (
    MixedTopicScenario,
    PhaseScheduleScenario,
    make_phase_schedule_scenario,
    parse_mix_ratio,
    parse_phase_schedule,
)
from simulator import Simulator


def _record(topic: str, expert: int) -> dict:
    return {
        "topic": topic,
        "n_experts": 4,
        "top_k": 1,
        "prefill_result": [[expert]],
        "n_decoding": 1,
        "decode_result": [[[expert]]],
    }


class PhaseScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sampled = {
            "coding": [_record("coding", 0), _record("coding", 1)],
            "math": [_record("math", 2), _record("math", 3)],
        }
        self.all_records = [rec for records in self.sampled.values() for rec in records]

    def test_parse_phase_schedule(self) -> None:
        self.assertEqual(
            parse_phase_schedule("coding:3, math:2"),
            [("coding", 3), ("math", 2)],
        )

    def test_phase_schedule_repeats_and_annotates_topic(self) -> None:
        scenario = PhaseScheduleScenario(
            self.sampled,
            schedule=[("coding", 3), ("math", 2)],
            seed=1,
        )

        batches = scenario.batches(batch_size=1)
        topics = [next(batches)[0]["_active_topic"] for _ in range(7)]

        self.assertEqual(
            topics,
            ["coding", "coding", "coding", "math", "math", "coding", "coding"],
        )

    def test_invalid_phase_schedule_fails_clearly(self) -> None:
        bad_specs = ["coding", "coding:0", "coding:-1", "coding:nope", ":3"]
        for spec in bad_specs:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    parse_phase_schedule(spec)

        with self.assertRaises(KeyError):
            make_phase_schedule_scenario(self.sampled, "history:1")

    def test_initial_strategy_topic_selects_topic_records(self) -> None:
        selected = _select_initial_strategy_records(
            self.sampled,
            self.all_records,
            initial_strategy="sampled_average",
            initial_strategy_topic="coding",
        )
        self.assertIs(selected, self.sampled["coding"])

        selected = _select_initial_strategy_records(
            self.sampled,
            self.all_records,
            initial_strategy="sampled_average",
            initial_strategy_topic=None,
        )
        self.assertIs(selected, self.all_records)

        with self.assertRaises(SystemExit):
            _select_initial_strategy_records(
                self.sampled,
                self.all_records,
                initial_strategy="sampled_average",
                initial_strategy_topic="history",
            )

    def test_phase_schedule_switches_immediately_after_eplb_update(self) -> None:
        scenario = PhaseScheduleScenario(
            self.sampled,
            schedule=[("coding", 2), ("math", 2)],
            seed=1,
        )
        cfg = SimConfig(
            n_experts=4,
            n_moe_layers=1,
            top_k=1,
            n_gpus=2,
            redundancy_gpus=0,
            batch_size=1,
            eplb_interval=2,
            initial_strategy="sampled_average",
            initial_strategy_topic="coding",
        )
        sim = Simulator(cfg, scenario, sampled_records=self.sampled["coding"])

        run = sim.run(n_batches=5, log_every=100)

        self.assertEqual(run.strategy_changes[0]["batch_idx"], 2)
        batch_two_topics = {
            event.active_topic for event in run.events if event.batch_id == 2
        }
        self.assertEqual(batch_two_topics, {"math"})

    def test_parse_mix_ratio_normalizes_in_scenario(self) -> None:
        self.assertEqual(
            parse_mix_ratio("coding:2, math:8"),
            [("coding", 2.0), ("math", 8.0)],
        )

        scenario = MixedTopicScenario(
            self.sampled,
            mix=[("coding", 2.0), ("math", 8.0)],
            seed=1,
        )

        self.assertEqual(
            scenario.mix_label,
            "mix(coding=0.200,math=0.800)",
        )

    def test_invalid_mix_ratio_fails_clearly(self) -> None:
        bad_specs = ["coding", "coding:0", "coding:-1", "coding:nope", ":3"]
        for spec in bad_specs:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    parse_mix_ratio(spec)

        with self.assertRaises(KeyError):
            MixedTopicScenario(self.sampled, mix=[("history", 1.0)])

    def test_mixed_scenario_samples_prompt_slots_and_labels_batch(self) -> None:
        scenario = MixedTopicScenario(
            self.sampled,
            mix=[("coding", 1.0), ("math", 1.0)],
            seed=3,
        )

        batch = next(scenario.batches(batch_size=12))
        prompt_topics = {record["_active_topic"] for record in batch}
        batch_labels = {record["_batch_mix"] for record in batch}

        self.assertEqual(batch_labels, {"mix(coding=0.500,math=0.500)"})
        self.assertTrue(prompt_topics.issubset({"coding", "math"}))
        self.assertIn("coding", prompt_topics)
        self.assertIn("math", prompt_topics)

    def test_mixed_scenario_uses_mix_label_in_events(self) -> None:
        scenario = MixedTopicScenario(
            self.sampled,
            mix=[("coding", 1.0), ("math", 1.0)],
            seed=3,
        )
        cfg = SimConfig(
            n_experts=4,
            n_moe_layers=1,
            top_k=1,
            n_gpus=2,
            redundancy_gpus=0,
            batch_size=4,
            eplb_interval=10,
            initial_strategy="sampled_average",
        )
        sim = Simulator(cfg, scenario, sampled_records=self.all_records)

        run = sim.run(n_batches=1, log_every=100)

        self.assertEqual(
            {event.active_topic for event in run.events},
            {"mix(coding=0.500,math=0.500)"},
        )


if __name__ == "__main__":
    unittest.main()
