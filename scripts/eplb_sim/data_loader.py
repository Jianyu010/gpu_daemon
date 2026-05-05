"""Load prompt corpora and sampled router traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_topic_prompts(data_dir: str) -> Dict[str, List[str]]:
    topics: Dict[str, List[str]] = {}
    for path in sorted(Path(data_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        prompts = obj.get("prompts", [])
        if not isinstance(prompts, list):
            raise ValueError(f"{path} has no list field named 'prompts'")
        topic = str(obj.get("topic", path.stem))
        topics[topic] = [str(prompt) for prompt in prompts]
    return topics


def load_sampled_results(sampled_path: str) -> Dict[str, List[Dict[str, Any]]]:
    path = Path(sampled_path)
    records: List[Dict[str, Any]] = []
    if path.is_dir():
        for item in sorted(path.iterdir()):
            if item.suffix == ".json":
                records.extend(_load_json_records(item))
            elif item.suffix == ".jsonl":
                records.extend(_load_jsonl_records(item))
    elif path.suffix == ".json":
        records.extend(_load_json_records(path))
    elif path.suffix == ".jsonl":
        records.extend(_load_jsonl_records(path))
    else:
        raise ValueError(f"Unsupported sampled path: {sampled_path}")

    by_topic: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        if record.get("type") == "metadata":
            continue
        by_topic.setdefault(str(record.get("topic", "unknown")), []).append(record)
    return by_topic


def infer_sample_shape(records: List[Dict[str, Any]]) -> Tuple[int, int, int]:
    explicit_n_experts = 0
    max_expert = -1
    max_layers = 0
    top_k = 0
    for record in records:
        if isinstance(record.get("n_experts"), int):
            explicit_n_experts = max(explicit_n_experts, int(record["n_experts"]))
        if isinstance(record.get("top_k"), int):
            top_k = max(top_k, int(record["top_k"]))
        prefill = record.get("prefill_result", [])
        max_layers = max(max_layers, len(prefill))
        for layer in prefill:
            values = _flatten_ints(layer)
            if values:
                max_expert = max(max_expert, max(values))
                top_k = max(top_k, _guess_top_k(layer))
        for step in record.get("decode_result", []):
            max_layers = max(max_layers, len(step))
            for layer in step:
                values = _flatten_ints(layer)
                if values:
                    max_expert = max(max_expert, max(values))
                    top_k = max(top_k, _guess_top_k(layer))
    if explicit_n_experts > 0:
        return explicit_n_experts, max_layers, top_k or 1
    if max_expert < 0:
        raise ValueError("Could not infer n_experts from sampled records")
    return max_expert + 1, max_layers, top_k or 1


def _load_json_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict) and isinstance(obj.get("records"), list):
        return [item for item in obj["records"] if isinstance(item, dict)]
    if isinstance(obj, dict) and "prompt" in obj:
        return [obj]
    return []


def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("type") != "metadata":
                    records.append(obj)
    return records


def _flatten_ints(obj: Any) -> List[int]:
    if isinstance(obj, int):
        return [obj]
    if isinstance(obj, list):
        out: List[int] = []
        for item in obj:
            out.extend(_flatten_ints(item))
        return out
    return []


def _guess_top_k(layer_obj: Any) -> int:
    if isinstance(layer_obj, list) and layer_obj and isinstance(layer_obj[0], list):
        return max(len(item) for item in layer_obj if isinstance(item, list))
    if isinstance(layer_obj, list):
        return len(layer_obj)
    return 1
