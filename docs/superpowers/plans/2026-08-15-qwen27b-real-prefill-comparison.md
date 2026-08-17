# Qwen3.6-27B Real Prefill Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Capture ten Transformers FP32-prefill reference matrices from the official BF16 Qwen3.6-27B checkpoint, replay the embedding matrices through TAPID with BF16 weights and FP32 activations, and report the exact numerical difference at the LM-head input boundary.

**Architecture:** Use persistent, provenance-checked safetensors artifacts to separate the two engines. A test-only one-stage SOP reuses the existing RMSNorm WorkerOP for the model-wide final norm. Python utilities own prompt definition, checkpoint tensor mapping, reference capture, TAPID replay, and offline metrics; generated real-model artifacts remain ignored.

**Tech Stack:** Python 3.12, PyTorch 2.11, Transformers 5.14, Accelerate, safetensors, CUDA C++17, TAPID ctypes shim, pytest, `canhazgpu` (`gpu run`), NVIDIA L20X (`sm_89`).

---

## File structure

- Create `tests/tools/qwen36_real_weights/prefill_common.py`: immutable model constants, prompt schema, hashing, artifact I/O, checkpoint tensor names/layout rules, production pipeline nodes, and metrics.
- Create `tests/tools/qwen36_real_weights/qwen36_prefill_reference.py`: Transformers FP32 reference capture.
- Create `tests/tools/qwen36_real_weights/qwen36_prefill_tapid.py`: BF16 checkpoint loading, DenseWeight construction, TAPID replay, and TAPID artifacts.
- Create `tests/tools/qwen36_real_weights/qwen36_prefill_compare.py`: offline provenance validation and ten-prompt report.
- Create `tests/tools/qwen36_real_weights/prompts.json`: the fixed ten prompts.
- Create `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`: CPU tests for schema, names, layouts, pipeline folding, and metrics.
- Create `tests/qwen27b_sops/final_norm_sop.cu`: F32 final RMSNorm SOP using the existing RMSNorm WorkerOP and the documented layer-63 `GdnNormScale` alias.
- Modify `tests/tools/qwen36_real_weights/README.md`: exact download/build/reference/TAPID/compare commands and GPU policy.

### Task 1: Lock prompt, artifact, and metric contracts with failing tests

**Files:**
- Create: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`
- Create: `tests/tools/qwen36_real_weights/prompts.json`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Add ten fixed prompts**

Write a JSON array containing exactly:

```json
[
  "Hello, world!",
  "The capital of France is",
  "Explain gravity in one sentence.",
  "Write a short Python function.",
  "今天天气很好。",
  "用一句话解释量子计算。",
  "2 + 2 =",
  "Once upon a time",
  "GPU kernels require careful synchronization.",
  "Translate 'good morning' into Spanish."
]
```

- [ ] **Step 2: Write failing unit tests**

Tests must include these concrete assertions (with `_FakeAbi` supplying the
four registered production SOP names and compiled caps):

```python
def test_prompt_file_has_ten_independent_nonempty_prompts():
    prompts = load_prompts(PROMPTS_PATH)
    assert len(prompts) == 10
    assert len(set(prompts)) == 10
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)

def test_gdn_tensor_names_and_layout_concatenation_order():
    qkv = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    z = torch.tensor([[5, 6]], dtype=torch.bfloat16)
    b = torch.tensor([[7, 8]], dtype=torch.bfloat16)
    a = torch.tensor([[9, 10]], dtype=torch.bfloat16)
    conv = torch.arange(8, dtype=torch.bfloat16).reshape(2, 1, 4)
    laid_out = layout_gdn_projections(qkv, z, b, a, conv)
    assert laid_out["qkvz"].float().tolist() == [[1, 3, 5], [2, 4, 6]]
    assert laid_out["ba"].float().tolist() == [[7, 9], [8, 10]]
    assert laid_out["conv"].float().tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert all(tensor.is_contiguous() for tensor in laid_out.values())

def test_fa_and_mlp_linear_weights_are_transposed_contiguously():
    weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    got = linear_kmajor(weight)
    assert got.shape == (3, 2)
    assert got.float().tolist() == [[0, 3], [1, 4], [2, 5]]
    assert got.is_contiguous()

def test_production_pipeline_has_129_steps_and_three_sections():
    pipeline = production_pipeline(_FakeAbi(), include_final_norm=True)
    assert pipeline._n_steps == 129
    assert len(pipeline._sections) == 3
    assert pipeline.names[-1] == "qwen27b_final_norm"

def test_artifact_round_trip_rejects_hash_or_shape_mismatch(tmp_path):
    path = tmp_path / "prompt-00.safetensors"
    tensors = reference_tensors_for_test(tokens=2)
    save_tensor_artifact(path, tensors)
    loaded = load_reference_artifact(path, expected_tokens=2)
    assert torch.equal(loaded["embedding"], tensors["embedding"])
    with pytest.raises(ValueError, match="tokens"):
        load_reference_artifact(path, expected_tokens=3)

def test_metrics_report_relative_rms_cosine_and_worst_coordinate():
    want = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    got = torch.tensor([[1.0, 2.0], [3.0, 5.0]])
    result = matrix_metrics(got, want)
    assert result["max_abs"] == 1.0
    assert result["worst_coordinate"] == [1, 1]
    assert 0.0 < result["rel_rms"] < 1.0
    assert 0.0 < result["cosine_similarity"] < 1.0

def test_final_norm_source_uses_f32_rmsnorm_and_alias_role():
    source = FINAL_NORM_SOURCE.read_text(encoding="utf-8")
    assert "qwen27b::op::RmsNorm" in source
    assert "DType::F32" in source
    assert "WeightRole::GdnNormScale" in source
    assert "REGISTER_SOP(qwen27b_final_norm" in source
```

The pipeline test uses a fake ABI registry with production SOP ids and caps
`MAX_SECTION_STEPS=8`, `MAX_PROGRAM_SECTIONS=3`, `MAX_PROGRAM_STEPS=512`.

- [ ] **Step 3: Run the tests and verify the red baseline**

Run:

```bash
PYTHONPATH=python:. pytest -q tests/tools/qwen36_real_weights/test_qwen36_prefill.py
```

Expected: collection or import failure because `prefill_common.py` and the final-norm SOP do not exist.

### Task 2: Implement the common contracts and checkpoint layout adapter

**Files:**
- Create: `tests/tools/qwen36_real_weights/prefill_common.py`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Add immutable constants and hashes**

Define the pinned model/revision, dimensions, artifact schema names, final-norm alias, `sha256_file`, canonical JSON hashing, prompt loading, checkpoint index loading, and provenance validation. Prompt loading rejects non-list JSON, counts other than ten, empty/non-string entries, and duplicate prompts.

- [ ] **Step 2: Add exact layer tensor names**

For a GDN layer, generate these checkpoint keys under
`model.language_model.layers.{layer}`:

```text
input_layernorm.weight
linear_attn.in_proj_qkv.weight
linear_attn.in_proj_z.weight
linear_attn.in_proj_b.weight
linear_attn.in_proj_a.weight
linear_attn.conv1d.weight
linear_attn.A_log
linear_attn.dt_bias
linear_attn.norm.weight
linear_attn.out_proj.weight
post_attention_layernorm.weight
mlp.gate_proj.weight
mlp.up_proj.weight
mlp.down_proj.weight
```

For a full-attention layer, generate input norm, `self_attn.{q,k,v,o}_proj`,
`self_attn.{q,k}_norm`, post-attention norm, and the three MLP projections.
Also require `model.language_model.norm.weight`.

- [ ] **Step 3: Add layout functions**

Validate BF16 dtype and production shapes, then return contiguous tensors with:

```python
qkvz = torch.cat((in_proj_qkv.T, in_proj_z.T), dim=1).contiguous()
ba = torch.cat((in_proj_b.T, in_proj_a.T), dim=1).contiguous()
conv = conv1d[:, 0, :].contiguous()
linear = checkpoint_weight.T.contiguous()
```

Return named logical weights for the 8 GDN roles, 7 attention roles, and 4 MLP roles. Across 64 layers this must produce 752 decoder bindings.

- [ ] **Step 4: Add production pipeline construction**

Build an eight-step production cadence using `qwen27b_gdn`, `qwen27b_fa`, and
`qwen27b_mlp`; emit `Repeat(group, count=15, stride=4, base=0)`, layers 60–63 as
an eight-node flat tail, and `Node("qwen27b_final_norm", 63)`. Assert 129
unrolled steps and three sections.

- [ ] **Step 5: Add artifact I/O and metrics**

Use `safetensors.torch.save_file/load_file` for CPU contiguous tensors. Require
`input_ids[int64]`, `embedding[float32]`, `decoder_output[float32]`, and
`lm_head_input[float32]` on the reference side and `output[float32]` on the
TAPID side. Metrics use float64 accumulation and return max/mean absolute
error, RMSE, relative max, relative RMS, cosine similarity, and `[token, col]`
worst coordinate.

- [ ] **Step 6: Run the common tests**

Run the Task 1 pytest command. Expected: contract/layout/metric tests pass;
the source test still fails until Task 3.

### Task 3: Add the test-only final RMSNorm SOP

**Files:**
- Create: `tests/qwen27b_sops/final_norm_sop.cu`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Implement the one-stage descriptor**

Create a SOP with:

```cpp
s.n_stages = 1u;
s.n_pingpong = 0u;
s.fetch = FetchRule::Single;
s.fanout = FanoutRule::SingleSink;
s.weight_src = WeightSource::DenseWeight;
s.handler = JobHandlerMode::WORKER;
s.out_pc = OutputPcPolicy::DefaultNext;
s.stage[0].dtype_code = (uint8_t)DType::F32;
s.stage[0].func = qwen27b::op::RmsNorm;
s.stage[0].directive = qwen27b::gdn_e2e::kFullRowDirective;
s.stage[0].dep = StageDependency::RowStripe;
s.stage[0].params.gemm.tile_m = 0u;
s.stage[0].params.gemm.tile_n = qwen27b::kHidden;
s.stage[0].params.gemm.tile_k = qwen27b::kHidden;
s.stage[0].params.weights.weight_roles =
    tapid::PackDenseWeightRoles(WeightRole::GdnNormScale);
```

Register it as `qwen27b_final_norm` at `qwen27b::node::FinalNorm`. Do not add a
WorkerOP or edit a core enum.

- [ ] **Step 2: Run source and boundary tests**

Run:

```bash
PYTHONPATH=python:. pytest -q tests/tools/qwen36_real_weights/test_qwen36_prefill.py
bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_sops
```

Expected: PASS. The Makefile wildcard automatically links the new SOP into
`tapid-pyshim` and `sop_gate_test`.

### Task 4: Implement Transformers reference capture

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_prefill_reference.py`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Implement model/module resolution**

Load `AutoTokenizer` and `AutoModelForCausalLM` from the local checkpoint with
`dtype=torch.float32`, `device_map="balanced"`, `attn_implementation="eager"`,
and `local_files_only=True`. Reuse the existing Qwen introspective candidate
paths to resolve the text decoder. Register temporary hooks on `embed_tokens`
and decoder layer 63; remove them in `finally`.

- [ ] **Step 2: Capture prompts independently**

For each prompt, tokenize without padding, move ids to the embedding device,
call only the text decoder with `use_cache=False`, and save embedding,
last-layer residual, and returned final-norm output as FP32 CPU tensors. The
manifest records per-prompt ids/tokens/shapes/files plus model, revision,
checkpoint-index hash, prompt hash, Transformers/PyTorch/CUDA/Python versions,
visible GPUs, and elapsed seconds.

- [ ] **Step 3: Add CLI validation**

Support `--checkpoint`, `--prompts`, `--output-dir`, and optional
`--prompt-indices`. Refuse a missing snapshot/index, existing nonempty output
with different provenance, invalid indices, non-finite matrices, or a model
whose resolved text stack does not contain 64 layers.

- [ ] **Step 4: Run CPU CLI/unit tests with mocked modules**

Run the selected pytest file. Expected: PASS without a GPU or checkpoint.

### Task 5: Implement full-checkpoint TAPID replay

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_prefill_tapid.py`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Implement shard discovery and loading**

Read the index, prove every required tensor is mapped, group names by shard,
and use `safe_open(shard_path, framework="pt", device="cpu")`. Validate each header
key before materializing tensors. Keep only tensors used by the text decoder
and final norm.

- [ ] **Step 2: Construct all DenseWeights**

Map layout outputs to ABI roles. Use checkpoint BF16 tensors directly for
linear, convolution, scalar-per-head, and gated-norm weights; all
transposes/concatenations remain BF16 and contiguous. Qwen3.6 ordinary RMSNorm
parameters are zero-centered, so materialize `(1 + checkpoint_weight)` as the
BF16 multiplicative scale expected by the unchanged WorkerOP. Bind final norm at layer
63 with `WEIGHT_ROLE_GDN_NORM_SCALE`. Require exactly 753 unique
`(layer_idx, role)` pairs and reject collisions.

- [ ] **Step 3: Replay reference embeddings**

Open `Session([0], synthetic_experts=False)`, bind once, launch, install the F32
production pipeline, and submit/fetch each `[tokens,5120]` embedding. Save
`output` plus a manifest containing the same checkpoint/prompt hashes, the
final-norm alias, actual GPU/library/CUDA versions, bind/run timings, and output
shapes. Support `--boundary final` and `--boundary decoder`; decoder mode omits
the final node for targeted diagnosis.

- [ ] **Step 4: Run CPU adapter tests**

Run the selected pytest file. Expected: PASS with fake ABI/Session objects and
small BF16 fixtures.

### Task 6: Implement offline comparison and documentation

**Files:**
- Create: `tests/tools/qwen36_real_weights/qwen36_prefill_compare.py`
- Modify: `tests/tools/qwen36_real_weights/README.md`
- Test: `tests/tools/qwen36_real_weights/test_qwen36_prefill.py`

- [ ] **Step 1: Implement comparison report**

Validate schema/model/revision/checkpoint-index/prompt hashes and prompt file
sets before loading matrices. Compute per-prompt metrics and aggregate
mean/median/max for every scalar metric. Set `diagnostic_trigger` when a prompt
has non-finite values, `rel_rms > 1e-3`, or `rel_max > 1e-2`; this field is not
a pass/fail verdict. Write deterministic JSON.

- [ ] **Step 2: Document exact commands**

Document CPU-only checkpoint acquisition, `sm_89` build, two-GPU Transformers
capture, one-GPU TAPID replay, offline comparison, and optional decoder-boundary
diagnostic. State that every CUDA command uses `gpu run` and that generated
artifacts are ignored.

- [ ] **Step 3: Run the complete local CPU gate**

```bash
PYTHONPATH=python:. pytest -q \
  tests/tools/qwen36_real_weights/test_qwen36_mlp_gate.py \
  tests/tools/qwen36_real_weights/test_qwen36_prefill.py
bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_sops
git diff --check
```

Expected: all tests and lint pass.

- [ ] **Step 4: Commit implementation**

```bash
git add tests/tools/qwen36_real_weights tests/qwen27b_sops/final_norm_sop.cu
git commit -m "test(issue121): compare real Qwen prefill with TAPID"
```

### Task 7: Prepare an isolated gpu_node checkout and checkpoint

**Files:**
- Remote create: `$HOME/software/gpu_daemon_issue121_prefill`
- Remote create: `/data/models/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9` through Hugging Face cache APIs

- [ ] **Step 1: Sync without touching the dirty shared checkout**

Create a fresh clone/worktree under the explicit issue directory, then transfer
the committed branch. Do not use `rsync --delete`. Verify remote HEAD and clean
status match local HEAD.

- [ ] **Step 2: Download the pinned snapshot without a GPU reservation**

Use `huggingface_hub.snapshot_download` with the immutable revision and
`local_files_only=False`, preferring the official endpoint and retrying through
`https://hf-mirror.com` only on the known DNS failure. Include config,
tokenizer/processor files, index, and all safetensor shards. Verify index SHA-256
and total shard bytes.

- [ ] **Step 3: Build CPU-side under no GPU reservation**

```bash
PATH=/usr/local/cuda/bin:$PATH make -j8 tapid-pyshim ARCH=sm_89
```

Expected: `build/libtapid_py.so` exists. Loading `Abi()` and registry listing is
CPU-only and includes `qwen27b_gdn`, `qwen27b_fa`, `qwen27b_mlp`, and
`qwen27b_final_norm`.

### Task 8: Execute the real GPU experiment

**Files:**
- Remote generate: `golden/real/issue121-prefill/**`

- [ ] **Step 1: Capture one reference prompt on two reserved GPUs**

```bash
gpu run --gpus 2 --wait 60m --timeout 90m \
  --note "issue121 Qwen27B Transformers FP32 prefill smoke" -- bash -lc \
  'issue121_checkpoint=/data/models/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 && \
   cd "$HOME/software/gpu_daemon_issue121_prefill" && PYTHONPATH=python:. \
   python3 tests/tools/qwen36_real_weights/qwen36_prefill_reference.py \
     --checkpoint "$issue121_checkpoint" --prompt-indices 0 \
     --output-dir golden/real/issue121-prefill/reference'
```

Expected: one valid reference tensor artifact and manifest entry.

- [ ] **Step 2: Replay the smoke prompt on one reserved GPU**

```bash
gpu run --gpus 1 --wait 60m --timeout 120m \
  --note "issue121 Qwen27B TAPID mixed-dtype prefill smoke" -- bash -lc \
  'issue121_checkpoint=/data/models/hub/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 && \
   cd "$HOME/software/gpu_daemon_issue121_prefill" && \
   TAPID_PY_LIB="$PWD/build/libtapid_py.so" PYTHONPATH=python:. \
   python3 tests/tools/qwen36_real_weights/qwen36_prefill_tapid.py \
     --checkpoint "$issue121_checkpoint" --prompt-indices 0 \
     --reference-dir golden/real/issue121-prefill/reference \
     --output-dir golden/real/issue121-prefill/tapid'
```

Expected: one `[tokens,5120]` finite TAPID artifact.

- [ ] **Step 3: Complete the remaining reference prompts**

Run the reference command for prompt indices 1–9 under a new two-GPU
reservation, reusing the loaded model within that process.

- [ ] **Step 4: Complete the remaining TAPID prompts**

Run the TAPID command for prompt indices 1–9 under a new one-GPU reservation,
binding the 753 weights once within that process.

- [ ] **Step 5: Compare offline**

```bash
PYTHONPATH=python:. python3 \
  tests/tools/qwen36_real_weights/qwen36_prefill_compare.py \
  --reference-dir golden/real/issue121-prefill/reference \
  --tapid-dir golden/real/issue121-prefill/tapid \
  --report golden/real/issue121-prefill/comparison.json
```

Expected: ten prompt rows and aggregate metrics with no provenance failure.

- [ ] **Step 6: Run targeted diagnosis only if triggered**

For the first trigger index, rerun TAPID with `--boundary decoder` and compare
against saved `decoder_output`. Record both metric sets in the final report.

### Task 9: Final verification and evidence handoff

**Files:**
- Modify only the implementation files above if a verified defect is found.

- [ ] **Step 1: Re-run local gates after any correction**

Run Task 6 Step 3 and remote smoke/full commands affected by the correction.

- [ ] **Step 2: Verify repository and artifact state**

```bash
git status --short --branch
git diff --check HEAD^..HEAD
```

Expected: clean implementation worktree; real checkpoint/matrices remain
ignored and only live on `gpu_node`.

- [ ] **Step 3: Report evidence**

Report the pinned revision/index hash, exact dtype semantics, token lengths,
GPU/runtime versions, per-prompt and aggregate metrics, worst coordinate,
timings, any diagnostic result, artifact location, limitations, and the exact
reproduction commands. Do not describe this as vLLM, decode, or a throughput
benchmark.
