"""
sampler.py — Inference data sampler (Stage 1).

For each prompt this module:
  1. Runs a full prefill forward pass and captures per-layer router TopK decisions.
  2. Autoregressively decodes up to max_new_tokens, capturing router decisions at every step.

Output schema per prompt:
  {
    "topic":          "...",
    "prompt":         "...",
    "prefill_result": [[e0, e1, ...], ...],        // n_moe_layers x (n_tokens * top_k)
    "n_decoding":     <int>,
    "decode_result":  [[[e0, e1], ...], ...]       // n_decoding x n_moe_layers x top_k
  }

Works with any HuggingFace model where the router is a Linear gate module reachable
via a dotted-path template (configure router_module_template in SamplerConfig).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


def _patch_transformers_remote_code_compat() -> None:
    """Provide small compatibility shims expected by older model remote code."""
    try:
        from transformers.utils import import_utils
        from transformers.cache_utils import DynamicCache
    except Exception:
        return

    if not hasattr(import_utils, "is_torch_fx_available"):
        def is_torch_fx_available() -> bool:
            try:
                import torch.fx  # noqa: F401
            except Exception:
                return False
            return True

        import_utils.is_torch_fx_available = is_torch_fx_available

    if not hasattr(DynamicCache, "from_legacy_cache"):
        DynamicCache.from_legacy_cache = classmethod(
            lambda cls, past_key_values=None: cls(past_key_values)
        )

    if not hasattr(DynamicCache, "to_legacy_cache"):
        DynamicCache.to_legacy_cache = lambda self: tuple(
            (key_states, value_states) for key_states, value_states, *_ in self
        )

    if not hasattr(DynamicCache, "get_usable_length"):
        DynamicCache.get_usable_length = lambda self, _new_seq_length=None, layer_idx=0: (
            self.get_seq_length(layer_idx)
        )

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())


def _resolve_device(requested: str) -> str:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.warning("CUDA requested but unavailable; using MPS instead.")
            return "mps"
        logger.warning("CUDA requested but unavailable; using CPU. Sampling will be slow.")
        return "cpu"
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        logger.warning("MPS requested but unavailable; using CPU. Sampling will be slow.")
        return "cpu"
    return requested


def _from_pretrained_without_missing_key_init(model_cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Avoid a Transformers 5 post-load init pass that is very slow for DeepSeek V2."""
    from transformers.modeling_utils import PreTrainedModel

    original = PreTrainedModel._initialize_missing_keys
    PreTrainedModel._initialize_missing_keys = lambda self, is_quantized: None
    try:
        return model_cls.from_pretrained(*args, **kwargs)
    finally:
        PreTrainedModel._initialize_missing_keys = original


class RouterHookCapture:
    """
    Registers forward-output hooks on each MoE gate (Linear) module.

    When a gate is called:
      output shape: (batch * seq_len, n_experts)   [logits, before softmax]

    The hook picks the top-k expert indices per token and stores them as a
    flat list per MoE layer index.
    """

    def __init__(self, top_k: Optional[int]):
        self.top_k = top_k
        # layer_idx (0-based MoE layer) → flat list of expert ids for the current step
        self._buffer: Dict[int, List[int]] = {}
        self._handles: list = []

    # ------------------------------------------------------------------ #
    # Hook management                                                       #
    # ------------------------------------------------------------------ #

    def register(self, model: Any, moe_layer_indices: List[int], template: str) -> None:
        """Attach output hooks to every MoE gate specified by *template*."""
        self.remove()
        for moe_idx, layer_idx in enumerate(moe_layer_indices):
            module = _resolve_module(model, template.format(i=layer_idx))
            if module is None:
                logger.warning(
                    "Could not find router module for layer %d via template '%s'",
                    layer_idx, template,
                )
                continue
            handle = module.register_forward_hook(self._make_hook(moe_idx))
            self._handles.append(handle)
        logger.debug("Registered %d router hooks", len(self._handles))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def clear_buffer(self) -> None:
        self._buffer.clear()

    # ------------------------------------------------------------------ #
    # Read results for a single forward pass                               #
    # ------------------------------------------------------------------ #

    def read(self, n_moe_layers: int) -> List[List[int]]:
        """
        Return the captured expert indices ordered by MoE layer.
        Each entry is a flat list of expert ids:
          length = n_tokens_in_this_step * top_k
        Missing layers (no activation captured) return an empty list.
        """
        return [self._buffer.get(i, []) for i in range(n_moe_layers)]

    # ------------------------------------------------------------------ #
    # Internal hook factory                                                #
    # ------------------------------------------------------------------ #

    def _make_hook(self, moe_idx: int):
        def hook(module: Any, inputs: Any, output: Any) -> None:
            with torch.no_grad():
                # DeepSeek V2 Lite gate returns (topK_indices, logits, aux_loss)
                if isinstance(output, tuple):
                    topk_ids = output[0]
                elif torch.is_tensor(output):
                    top_k = self.top_k or _infer_top_k_from_module(module) or 1
                    topk_ids = torch.topk(output, k=top_k, dim=-1).indices
                else:
                    return
                self._buffer[moe_idx] = topk_ids.detach().reshape(-1).cpu().tolist()
        return hook


# ---------------------------------------------------------------------------
# Module resolution helper
# ---------------------------------------------------------------------------

def _resolve_module(root: Any, dotted_path: str) -> Optional[Any]:
    """Walk a dotted attribute path from *root* and return the final object."""
    obj = root
    for attr in dotted_path.split("."):
        obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


def _infer_top_k_from_module(module: Any) -> Optional[int]:
    for attr in ("top_k", "num_experts_per_tok", "moe_top_k"):
        value = getattr(module, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def infer_model_n_experts(model: Any) -> Optional[int]:
    cfg = getattr(model, "config", None)
    for attr in ("n_routed_experts", "num_experts", "n_experts", "moe_num_experts"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    max_expert = -1
    pattern = re.compile(r"\.mlp\.experts\.(\d+)(?:\.|$)")
    for name, _module in model.named_modules():
        match = pattern.search(name)
        if match:
            max_expert = max(max_expert, int(match.group(1)))
    return max_expert + 1 if max_expert >= 0 else None


def infer_model_top_k(model: Any) -> Optional[int]:
    cfg = getattr(model, "config", None)
    for attr in ("num_experts_per_tok", "moe_top_k", "top_k"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    for _name, module in model.named_modules():
        value = _infer_top_k_from_module(module)
        if value is not None:
            return value
    return None


# ---------------------------------------------------------------------------
# Main sampler class
# ---------------------------------------------------------------------------

class InferenceSampler:
    """
    Runs HuggingFace model inference and captures per-layer MoE routing decisions.

    Usage
    -----
    >>> cfg = SamplerConfig(model_name="/home/models/DeepSeek-V2-Lite/", ...)
    >>> sampler = InferenceSampler(cfg)
    >>> sampler.run_all()   # processes all topics in cfg.data_dir
    """

    def __init__(self, config: "SamplerConfig"):  # noqa: F821 (forward ref)
        self.cfg = config
        self._tokenizer = None
        self._model = None
        self._capture = RouterHookCapture(top_k=config.top_k)

    # ------------------------------------------------------------------ #
    # Model lifecycle                                                       #
    # ------------------------------------------------------------------ #

    def load_model(self) -> None:
        """Load tokenizer and model (lazy — called on first use)."""
        _patch_transformers_remote_code_compat()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading tokenizer: %s", self.cfg.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.model_name,
            use_fast=True,
            trust_remote_code=self.cfg.trust_remote_code,
        )
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        logger.info("Loading model: %s", self.cfg.model_name)
        device = _resolve_device(self.cfg.device)

        dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        kwargs: Dict[str, Any] = dict(dtype=dtype)
        if self.cfg.load_in_8bit or self.cfg.load_in_4bit:
            kwargs["device_map"] = "auto"
        if self.cfg.load_in_8bit:
            kwargs["load_in_8bit"] = True
        elif self.cfg.load_in_4bit:
            kwargs["load_in_4bit"] = True

        self._model = _from_pretrained_without_missing_key_init(
            AutoModelForCausalLM,
            self.cfg.model_name,
            trust_remote_code=self.cfg.trust_remote_code,
            **kwargs,
        )
        if "device_map" not in kwargs:
            logger.info("Moving model to %s", device)
            start = time.perf_counter()
            self._model.to(torch.device(device))
            logger.info("Moved model to %s in %.1fs", device, time.perf_counter() - start)
        self._model.eval()

        self.cfg.n_experts = self.cfg.n_experts or infer_model_n_experts(self._model)
        self.cfg.top_k = self.cfg.top_k or infer_model_top_k(self._model)
        if self.cfg.top_k is None:
            raise RuntimeError("Could not infer router top_k from model; set SamplerConfig.top_k")
        self._capture.top_k = self.cfg.top_k

        # Register routing hooks
        self._capture.register(
            self._model,
            moe_layer_indices=self.cfg.moe_layer_indices,
            template=self.cfg.router_module_template,
        )
        logger.info("Model ready. MoE layers hooked: %d", self.cfg.n_moe_layers)

    def unload_model(self) -> None:
        self._capture.remove()
        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------ #
    # Single-prompt sampling                                               #
    # ------------------------------------------------------------------ #

    def sample_prompt(self, prompt: str, topic: str = "") -> Dict[str, Any]:
        """
        Run inference for *prompt* and return the routing record.

        Returns
        -------
        dict with keys: topic, prompt, prefill_result, n_decoding, decode_result
        """
        if self._model is None:
            self.load_model()

        assert self._tokenizer is not None

        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids: torch.Tensor = inputs["input_ids"].to(self._model.device)
        attention_mask: torch.Tensor = inputs["attention_mask"].to(self._model.device)

        decode_results: List[List[List[int]]] = []

        with torch.no_grad():
            # ── Prefill ────────────────────────────────────────────────────
            self._capture.clear_buffer()
            start = time.perf_counter()
            out = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            logger.info("Prefill forward completed in %.1fs", time.perf_counter() - start)
            prefill_result = self._capture.read(self.cfg.n_moe_layers)
            past_kv = out.past_key_values

            # Seed the first decode token
            if self.cfg.greedy_decode:
                next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(out.logits[:, -1, :], dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # ── Decode ─────────────────────────────────────────────────────
            eos_id = self._tokenizer.eos_token_id
            decode_start = time.perf_counter()
            for _step in range(self.cfg.max_new_tokens):
                if eos_id is not None and next_token.item() == eos_id:
                    break

                self._capture.clear_buffer()
                attention_mask = torch.cat(
                    [attention_mask, torch.ones_like(next_token, device=attention_mask.device)],
                    dim=1,
                )
                out = self._model(
                    input_ids=next_token,
                    attention_mask=attention_mask,
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values
                step_result = self._capture.read(self.cfg.n_moe_layers)
                decode_results.append(step_result)

                if self.cfg.greedy_decode:
                    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(out.logits[:, -1, :], dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
            logger.info(
                "Decode completed: %d step(s) in %.1fs",
                len(decode_results),
                time.perf_counter() - decode_start,
            )

        return {
            "topic": topic,
            "prompt": prompt,
            "n_experts": self.cfg.n_experts,
            "top_k": self.cfg.top_k,
            "prefill_result": prefill_result,          # n_moe_layers × [expert_ids...]
            "n_decoding": len(decode_results),
            "decode_result": decode_results,            # n_decoding × n_moe_layers × [expert_ids...]
        }

    # ------------------------------------------------------------------ #
    # Batch topic sampling                                                 #
    # ------------------------------------------------------------------ #

    def sample_topic(
        self,
        topic_key: str,
        prompts: List[str],
        output_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Sample all *prompts* for a given topic and optionally save results.
        """
        if self._model is None:
            self.load_model()

        if self.cfg.max_prompts is not None:
            prompts = prompts[:self.cfg.max_prompts]

        records: List[Dict[str, Any]] = []

        for idx, prompt in enumerate(prompts):
            logger.info("[%s] Sampling prompt %d/%d", topic_key, idx + 1, len(prompts))
            try:
                record = self.sample_prompt(prompt, topic=topic_key)
                records.append(record)
            except Exception as exc:
                logger.exception("Failed prompt %d in topic %s: %s", idx, topic_key, exc)
                continue

            # Checkpoint every 50 prompts
            if output_path and (idx + 1) % 50 == 0:
                _save_json(records, output_path)
                logger.info("Checkpoint saved (%d records)", len(records))

        if output_path:
            _save_json(records, output_path)
            logger.info("Saved %d records → %s", len(records), output_path)

        return records

    def run_all(self) -> None:
        """
        Process every topic JSON in cfg.data_dir and write results to cfg.output_dir.
        Skips topics whose output file already exists (resumable).
        """
        from data_loader import load_topic_prompts  # local import to avoid circulars

        topics = load_topic_prompts(self.cfg.data_dir)
        if not topics:
            logger.warning("No topics found in %s", self.cfg.data_dir)
            return

        os.makedirs(self.cfg.output_dir, exist_ok=True)

        for topic_en, prompts in topics.items():
            if self.cfg.max_prompts is not None:
                prompts = prompts[: self.cfg.max_prompts]

            # Derive a safe filename from the topic
            safe_name = topic_en.lower().replace(" ", "_").replace("/", "_")
            out_path = os.path.join(self.cfg.output_dir, f"{safe_name}.json")

            if os.path.exists(out_path):
                logger.info("Skipping '%s' — output already exists at %s", topic_en, out_path)
                continue

            logger.info("=== Topic: %s (%d prompts) ===", topic_en, len(prompts))
            self.sample_topic(topic_en, prompts, output_path=out_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
