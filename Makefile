NVCC := nvcc
SRC_DIR := src
INC_DIR := include
BUILD_DIR := build

ARCH ?= sm_80
DEBUG ?= 0
# ABI capacities: rebuild all targets when changing these values. A800 (108 SMs)
# needs WORKERS <= 100; RTX 3090 (82 SMs) needs WORKERS <= 74.
MAX_DEVICES ?= 8
# The deployment profile supplies defaults; explicit capacity knobs still win.
PROFILE ?=
N_WORKERS ?=
ifeq ($(PROFILE),a100)
  WORKERS ?= $(if $(N_WORKERS),$(N_WORKERS),99)
  MAX_TOKENS ?= 2560
  TOKEN_BUFFERS ?= 8
else
  WORKERS ?= 120
  MAX_TOKENS ?= 10240
  TOKEN_BUFFERS ?= 16
endif
# Model-side source tree (Phase 3): models/workerop/{common,$(MODEL)}/*.cu and
# models/sop/{common,$(MODEL)}/*.cu. MODEL selects which per-model directory
# the *_WORKEROP_SRCS/*_SOP_SRCS wildcards below pick up; models/*/common/ is
# always linked regardless of MODEL.
MODEL ?= qwen3_6_27b_dense
GDN_ACCUM ?= 0
GDN_HF_OPERANDS ?= 0
GDN_HF_CHUNK ?= 0
FA_HF_OPERANDS ?= 0
MOE_HF_FFN ?= 0
EP_SUM_PREFIX ?= $(if $(filter qwen3_5_122b_moe,$(MODEL)),$(if $(filter 1,$(MOE_HF_FFN)),8,0),0)
ROUTER_ACCUM ?= 5
EP_ROUTE_DEBUG ?= 0
WORKER_TIMELINE ?= 0
ifeq ($(MODEL),qwen3_5_122b_moe)
  CAPACITY_FLAGS_EXTRA := -DTAPID_GDN_ACCUMULATION=$(GDN_ACCUM) -DTAPID_ROUTER_ACCUMULATION=$(ROUTER_ACCUM) -DTAPID_GDN_HF_OPERANDS=$(GDN_HF_OPERANDS) -DTAPID_GDN_HF_CHUNK=$(GDN_HF_CHUNK) -DTAPID_FA_HF_OPERANDS=$(FA_HF_OPERANDS) -DTAPID_MOE_HF_FFN=$(MOE_HF_FFN)
endif
ifeq ($(WORKER_TIMELINE),1)
  CAPACITY_FLAGS_EXTRA += -DTAPID_TEST_WORKER_TIMELINE
endif

CCCL_INCLUDE ?=
INC_FLAGS := $(if $(CCCL_INCLUDE),-I$(CCCL_INCLUDE)) -I$(INC_DIR) -I.
STD_FLAGS := -std=c++17
ARCH_FLAGS := -arch=$(ARCH)
RDC_FLAGS := -rdc=true

ifeq ($(DEBUG),1)
  OPT_FLAGS := -O0 -g -G -lineinfo -DTAPID_STAGING_DEBUG
else
  OPT_FLAGS := -O2
endif

WARN_FLAGS :=
CAPACITY_FLAGS := -DTAPID_MAX_DEVICES=$(MAX_DEVICES) -DTAPID_WORKERS=$(WORKERS) -DTAPID_MAX_TOKENS=$(MAX_TOKENS) -DTAPID_TOKEN_BUFFERS=$(TOKEN_BUFFERS) -DTAPID_EP_SUM_PREFIX=$(EP_SUM_PREFIX) $(CAPACITY_FLAGS_EXTRA)
ifeq ($(EP_ROUTE_DEBUG),1)
  CAPACITY_FLAGS += -DTAPID_EP_ROUTE_DEBUG
endif
# Upstream A100 deployment profile and aliases remain supported. N_WORKERS
# trims its worker default; WORKERS/MAX_TOKENS/TOKEN_BUFFERS explicitly override
# profile defaults, keeping every ABI participant on the same capacity values.
PYSHIM_SLABS ?= 4
ifeq ($(PROFILE),a100)
  PYSHIM_SLABS := 16
  PROFILE_FLAGS := -DTAPID_WORKERS_PER_DEVICE=$(WORKERS) -DTAPID_N_TOKEN_BUFFER=$(TOKEN_BUFFERS) -DTAPID_N_WORK_SLABS=16
endif
NVCC_FLAGS := $(INC_FLAGS) $(STD_FLAGS) $(OPT_FLAGS) $(ARCH_FLAGS) $(RDC_FLAGS) $(WARN_FLAGS) $(CAPACITY_FLAGS) $(PROFILE_FLAGS)

# Header dependency tracking. Without it a header-only change (config.cuh caps,
# a struct field) rebuilds NOTHING, so the next `make` links objects that disagree
# about a shared type — with -rdc=true that surfaces as
#   nvlink error : Size doesn't match for 'd_config' in 'build/<x>.o'
# because every .cu sees a different sizeof(DeviceConfig). Applied to the -c rules
# only: the single-shot flagged targets (-DTAPID_TEST_*) compile whole source lists
# in one invocation and produce no .o to attach a .d to.
DEPFLAGS := -MMD -MP

# Header list for the single-shot targets. Those rules compile a whole source list
# in ONE nvcc invocation, so there is no .o to hang a .d off — and without this a
# header-only change leaves the previous binary in place. That failure is quieter
# than the nvlink one: the gate runs, passes, and reports on code you did not build.
# Coarse on purpose (any header rebuilds every single-shot binary): these are gate
# binaries built rarely, and the alternative is trusting a stale pass.
TOOLS_DIR := tools
MODELS_DIR := models
TESTS_COMMON_DIR := tests/common
HEADERS := $(shell find $(INC_DIR) $(MODELS_DIR) $(TESTS_COMMON_DIR) $(TOOLS_DIR) -name '*.cuh' -o -name '*.h')
# Recipes below pass $(NVCC_INPUTS) instead of $^: the header prerequisites exist to
# trigger a rebuild, and nvcc must not be handed a .cuh ("nvcc fatal: Don't know what
# to do with 'include/core/device_side/worker/func_registry.cuh'"). Recursive '=' so it expands per recipe.
NVCC_INPUTS = $(filter-out $(HEADERS),$^)

# Core source tree (Phase 2): host+device-shared / host-only / device-daemon /
# device-worker .cu files live under src/core/*, mirroring include/core/*. Each
# wildcard is one directory level, same shape as the models/workerop/common/
# wildcard below, so basenames stay flat under build/ (see CU_OBJS/COMMON_WORKEROP_OBJS).
# pyshim.cu, tapid_runtime.cu and tapid_layer_shape.cu stay OUT of the
# core/host_side wildcard on purpose — same as when they lived in src/tapid/
# and were outside the old flat $(SRC_DIR)/*.cu wildcard: they are single-shot
# ABI/facade TUs added only by the targets that name them explicitly (PYSHIM_SRCS,
# RUNTIME_API_LIB_CU_SRCS), never part of the plain library object set.
CORE_SHARED_SRCS     := $(wildcard $(SRC_DIR)/core/shared/*.cu)
CORE_HOST_SIDE_SRCS  := $(filter-out $(SRC_DIR)/core/host_side/pyshim.cu $(SRC_DIR)/core/host_side/tapid_runtime.cu $(SRC_DIR)/core/host_side/tapid_layer_shape.cu,$(wildcard $(SRC_DIR)/core/host_side/*.cu))
CORE_DAEMON_SRCS     := $(wildcard $(SRC_DIR)/core/device_side/daemon/*.cu)
CORE_WORKER_SRCS     := $(wildcard $(SRC_DIR)/core/device_side/worker/*.cu)
CORE_SRCS            := $(CORE_SHARED_SRCS) $(CORE_HOST_SIDE_SRCS) $(CORE_DAEMON_SRCS) $(CORE_WORKER_SRCS)

# models/sop/common/*.cu (the in-tree Legacy/TestA/TestB SOP registrations,
# formerly src/sops_builtin.cu) lived directly under src/ pre-Phase-3, so the
# flat $(SRC_DIR)/*.cu wildcard below picked it up automatically — folding it
# into CU_SRCS here keeps that same automatic membership post-move. The two
# targets that used to filter src/sops_builtin.cu OUT of $(CU_SRCS)
# (SOP_TEST_LIB_CU_SRCS, WHEEL_E2E_LIB_CU_SRCS) now filter out its new path.
SOP_COMMON_SRCS      := $(wildcard $(MODELS_DIR)/sop/common/*.cu)

CU_SRCS      := $(wildcard $(SRC_DIR)/*.cu) $(CORE_SRCS) $(SOP_COMMON_SRCS)
COMMON_WORKEROP_SRCS := $(wildcard $(MODELS_DIR)/workerop/common/*.cu)
CPP_SRCS     := $(wildcard $(SRC_DIR)/*.cpp)
# CU_SRCS now spans several directories at different depths (flat src/,
# src/core/shared/, src/core/host_side/, src/core/device_side/{daemon,worker}/,
# models/sop/common/), so a single patsubst prefix no longer works. Objects stay
# flat under build/ by basename instead — the same convention the flag-set
# `setobj` macro already uses below, and safe because basenames are unique
# across these directories (see the vpath comment).
CU_OBJS      := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(basename $(notdir $(CU_SRCS)))))
COMMON_WORKEROP_OBJS := $(patsubst $(MODELS_DIR)/workerop/common/%.cu,$(BUILD_DIR)/%.o,$(COMMON_WORKEROP_SRCS))
CPP_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
ALL_CU_OBJS  := $(CU_OBJS) $(COMMON_WORKEROP_OBJS)
# Entrypoint objects each define main(); never link more than one into a binary.
# src/core/apps/tapid_main.cu is the only entrypoint under src/ (the service CLI); the
# self-test app's entrypoint lives in tests/st/core/ (TAPID_TEST_MAIN_OBJ below), so the
# CU_SRCS wildcard never picks it up.
ENTRY_OBJS   := $(BUILD_DIR)/tapid_main.o
LIB_CU_OBJS  := $(filter-out $(ENTRY_OBJS),$(ALL_CU_OBJS))

# Consume the .d files DEPFLAGS emits. Wildcard rather than a derived list: only
# objects that have actually been built have one, and a fresh tree has none.
# `-MP` adds phony targets for each header so deleting or renaming a header does
# not wedge make with "No rule to make target".
-include $(wildcard $(BUILD_DIR)/*.d)
-include $(wildcard $(BUILD_DIR)/o-*/*.d)

# ---- Flag-set object sets ----------------------------------------------------
# The heavy test targets differ ONLY by -D flags, and objects from different flag
# sets can never be linked together: TAPID_TEST_PIPELINE_TRACE adds a field to
# DeviceConfig, so a mixed link is the nvlink "Size doesn't match for 'd_config'"
# failure. That is why these were single-shot compiles of the whole source list.
#
# But the sharing unit is the FLAG SET, not the TARGET. Nine targets collapse to
# five sets, and -- the bigger win -- one nvcc invocation compiles its input files
# STRICTLY SERIALLY, so `make -j` could never touch the inner loop. Per-file objects
# hand that work back to make: measured 68s -> 11s at -j8 for one 15-file set.
#
# Each set gets its own object directory. Nothing links across directories.
SETS := coord trace wheel full sopdev pyshim profilepy sopgate_profile
SETFLAGS_coord := -DTAPID_TEST_COORD
SETFLAGS_trace := -DTAPID_TEST_PIPELINE_TRACE
SETFLAGS_wheel := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9
SETFLAGS_full  := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9 -DTAPID_TEST_COORD
SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4
# Same -D set as `trace` (so libtapid_py.so and sop_gate_test agree on every ABI
# struct) plus -fPIC, which a shared library needs on every object AND on the
# device-link object. It rides in SETFLAGS rather than in a new rule because
# OBJSET_RULES already threads SETFLAGS through both compile patterns.
# WORK_SLABS (2026-09-23, vLLM concurrency bench): the dev default
# (config.cuh: MAX_BARRIER_FREE_DEPTH + 1) fits only ONE prefill pipeline in
# the work-pool budget (budget starve at the 2nd concurrent submit), so the
# concurrency value is a DEPLOYMENT value — it rides TAPID_N_WORK_SLABS in
# PROFILE_FLAGS like every other capacity knob. Pinning it here as
# -DTAPID_TEST_WORK_SLABS=16 would win the TAPID_TEST_ branch in config.cuh
# and force 16 slabs on every profile, leaking a deployment need into the
# normal configuration; with the pin removed, PROFILE=a100 builds give pyshim
# the same 16 it always had, and an unset profile keeps the core default.
# TAPID_TEST_TOKEN_BUFFERS is unreferenced by the current config.cuh — kept
# for ABI-comment history only.
# PYSHIM_SLABS: 4 is the normal configuration (sopdev/profilepy agree);
# PROFILE=a100 overrides to 16 — the 2026-09-23 vLLM concurrency-bench value
# (the core default, config.cuh MAX_BARRIER_FREE_DEPTH + 1, fits only ONE
# prefill pipeline in the work-pool budget). The knob keeps the deployment
# value out of the flag set: a pinned -DTAPID_TEST_WORK_SLABS=16 here would
# win the TAPID_TEST_ branch in config.cuh on every profile.
SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=$(PYSHIM_SLABS) -DTAPID_TEST_TOKEN_BUFFERS=2 -Xcompiler -fPIC
SETFLAGS_profilepy := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_CORE_PROFILE -DTAPID_TEST_WORK_SLABS=4 -DTAPID_TEST_TOKEN_BUFFERS=2 -Xcompiler -fPIC
# Issue #122 per-SOP profile runner: sop_gate_test rebuilt as an EXECUTABLE
# (no -fPIC, no TOKEN_BUFFERS override) with TAPID_TEST_CORE_PROFILE on, so the
# --profile-bin door can dump a raw CoreProfile blob per SOP. Distinct from
# profilepy because executables don't need -fPIC, and we want the production
# N_TOKEN_BUFFER (so chain/residual cases use the real ring depth).
SETFLAGS_sopgate_profile := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_CORE_PROFILE -DTAPID_TEST_WORK_SLABS=4
SETFLAGS_none  :=
# The flagless set is build/ itself, already built for the production targets --
# runtime_api and qwen27b_kernel_test link those objects instead of recompiling them.

# vpath lets one pattern rule per set cover every source directory. Basenames are
# unique across these directories; a collision would silently build the wrong file.
vpath %.cu $(SRC_DIR) $(MODELS_DIR)/workerop/common $(MODELS_DIR)/sop/common $(SRC_DIR)/tapid $(SRC_DIR)/core/shared $(SRC_DIR)/core/host_side $(SRC_DIR)/core/device_side/daemon $(SRC_DIR)/core/device_side/worker tests/st/core tests/st/core/step6p5 tests/st/core/step6p5/phase5a_step6p5_kernels tests/st/models $(MODELS_DIR)/workerop/$(MODEL) $(MODELS_DIR)/sop/$(MODEL) $(MODELS_DIR)/workerop/qwen3_6_27b_dense scripts/benchmark
vpath %.cpp $(SRC_DIR)

# setobj: source list -> object paths inside a set's directory.
setobj = $(patsubst %,$(BUILD_DIR)/o-$(1)/%.o,$(basename $(notdir $(2))))

define OBJSET_RULES
$$(BUILD_DIR)/o-$(1):
	mkdir -p $$@
$$(BUILD_DIR)/o-$(1)/%.o: %.cu | $$(BUILD_DIR)/o-$(1)
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) $$(DEPFLAGS) -c $$< -o $$@
$$(BUILD_DIR)/o-$(1)/%.o: %.cpp | $$(BUILD_DIR)/o-$(1)
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) $$(DEPFLAGS) -x c++ -c $$< -o $$@
endef
$(foreach s,$(SETS),$(eval $(call OBJSET_RULES,$(s))))

# Profiling expands SBW's per-lane accounting enough for nvcc to consume the
# architectural 255-register ceiling (the uninstrumented SBW uses 112). That
# changes daemon scheduling even in runtime Off mode. Keep only this profiler
# object at the original SBW register envelope; WorkerOP objects retain their
# natural high register counts and are not compiled with this cap.
$(BUILD_DIR)/o-profilepy/scheduler_daemons.o: $(SRC_DIR)/core/device_side/daemon/scheduler_daemons.cu | $(BUILD_DIR)/o-profilepy
	$(NVCC) $(NVCC_FLAGS) $(SETFLAGS_profilepy) --maxrregcount=112 $(DEPFLAGS) -c $< -o $@
$(BUILD_DIR)/o-sopgate_profile/scheduler_daemons.o: $(SRC_DIR)/core/device_side/daemon/scheduler_daemons.cu | $(BUILD_DIR)/o-sopgate_profile
	$(NVCC) $(NVCC_FLAGS) $(SETFLAGS_sopgate_profile) --maxrregcount=112 $(DEPFLAGS) -c $< -o $@

# -rdc=true needs a device link before the host link, per executable.
# $(1)=set  $(2)=target path  $(3)=objects
define LINK_SET
$(2): $(3) | $$(BUILD_DIR)
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) -dlink $(3) -o $(2)_dlink.o
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) $(3) $(2)_dlink.o -o $(2)
endef

# Same two steps for a shared library. The -dlink step is NOT optional under
# -rdc=true: without it every cross-TU __device__ reference in the .so is
# unresolved at dlopen time, which ctypes reports as a bare OSError with no hint.
# $(1)=set  $(2)=target path  $(3)=objects
define LINK_SHARED
$(2): $(3) | $$(BUILD_DIR)
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) -dlink $(3) -o $(2)_dlink.o
	$$(NVCC) $$(NVCC_FLAGS) $$(SETFLAGS_$(1)) -shared $(3) $(2)_dlink.o -o $(2)
endef

DLINK_OBJ := $(BUILD_DIR)/dlink.o
TARGET    := $(BUILD_DIR)/tapid_test
# Self-test app entrypoint (build/tapid_test). Not core: it names the op it runs.
TAPID_TEST_MAIN_OBJ := $(BUILD_DIR)/tapid_test_main.o

# Phase 4.5 — tapid service daemon CLI
TAPID_MAIN_OBJ := $(BUILD_DIR)/tapid_main.o
TAPID_DLINK    := $(BUILD_DIR)/tapid_dlink.o
TAPID_TARGET   := $(BUILD_DIR)/tapid

IPC_E2E_SRCS   := tests/st/core/ipc_e2e_runner.cu
IPC_E2E_OBJ    := $(BUILD_DIR)/ipc_e2e_runner.o
IPC_E2E_DLINK  := $(BUILD_DIR)/ipc_e2e_dlink.o
IPC_E2E_TARGET := $(BUILD_DIR)/ipc_e2e_runner
PHASE3_E2E_SRCS   := tests/st/core/phase3_e2e_runner.cu
PHASE3_E2E_OBJ    := $(BUILD_DIR)/phase3_e2e_runner.o
PHASE3_E2E_DLINK  := $(BUILD_DIR)/phase3_e2e_dlink.o
PHASE3_E2E_TARGET := $(BUILD_DIR)/phase3_e2e_runner

PHASE4_E2E_SRCS   := tests/st/core/phase4_e2e_runner.cu
PHASE4_E2E_OBJ    := $(BUILD_DIR)/phase4_e2e_runner.o
PHASE4_E2E_DLINK  := $(BUILD_DIR)/phase4_e2e_dlink.o
PHASE4_E2E_TARGET := $(BUILD_DIR)/phase4_e2e_runner

# Phase 4B coord-registry E2E — built with -DTAPID_TEST_COORD so the TestEcho dummy is
# compiled in. Standalone single-shot compile (own flag set), so it never mixes objects
# with the flagless production targets above.
COORD_E2E_SRC     := tests/st/core/coord_registry_runner.cu
COORD_E2E_TARGET  := $(BUILD_DIR)/coord_registry_runner
COORD_REGISTRY_TEST_SRC := tests/st/core/coord_registry_test.cu
COORD_REGISTRY_TEST_TARGET := $(BUILD_DIR)/coord_registry_test
COORD_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(COMMON_WORKEROP_SRCS)

# Standalone expert-FFN kernel correctness test (no daemon objects; single-shot compile).
EXPERT_FFN_TEST_TARGET := $(BUILD_DIR)/expert_ffn_test

# Phase 5a Step 1 data-substrate gate (no daemon objects; single-shot compile).
DATABLOCK_TEST_TARGET := $(BUILD_DIR)/datablock_test

# Phase 5a Step 2 Pipeline gate. Gate A (host) runs on CPU; Gate B (device) needs a GPU.
PIPELINE_TEST_TARGET := $(BUILD_DIR)/pipeline_test

# Phase 5a Step 3 SOP gate. Built without production builtins so test TUs prove the
# public SDK registrar path can supply SOPs and worker descriptors.
SOP_TEST_TARGET := $(BUILD_DIR)/sop_test

# Phase 5a Step 4 WorkerOP ABI gate. Built with the in-tree FFN WorkerOP body TU
# and registry storage only; no daemon launch required.
WORKEROP_TEST_TARGET := $(BUILD_DIR)/workerop_test

# Phase 5a Step 4.5 Tier-1 two-wheel E2E gate (DESIGN_step4p5 §2.8). Single-shot with
# the trace flag + the multi-frontier N_WORK_SLABS test knob (issue #37).
WHEEL_E2E_TARGET := $(BUILD_DIR)/wheel_e2e_test

# Phase 5a Step 4.5 Tier-2/3 movement E2E gate. Starts with the T2.0 P2P
# transport-branch probe; payload movement cases land behind the same binary.
MOVEMENT_E2E_TARGET := $(BUILD_DIR)/movement_e2e_test

# Phase 5a Step 6 — SDK drop-in + runtime facade gates. The drop-in TUs prove a
# brand-new developer TU compiles public-header-only and registers into the
# shared lists; runtime_api_test exercises the TapidRuntime facade end-to-end.
SDK_DROPIN_LAYER_SHAPE_TEST_TARGET := $(BUILD_DIR)/sdk_dropin_layer_shape_test
SDK_DROPIN_WORKEROP_TEST_TARGET    := $(BUILD_DIR)/sdk_dropin_workerop_test
SDK_DROPIN_SOP_TEST_TARGET         := $(BUILD_DIR)/sdk_dropin_sop_test
SDK_DROPIN_COORD_TEST_TARGET       := $(BUILD_DIR)/sdk_dropin_coord_test
RUNTIME_API_TEST_TARGET            := $(BUILD_DIR)/runtime_api_test
DENSEWEIGHT_GPU_TEST_TARGET        := $(BUILD_DIR)/denseweight_gpu_test
RUNTIME_SHAPE_TEST_TARGET          := $(BUILD_DIR)/runtime_shape_test
GROUP_RUNTIME_TEST_TARGET          := $(BUILD_DIR)/group_runtime_test
# Step 6.5 target + developer-TU list (defined early so the phony alias below
# resolves; the build rule lives further down with the other single-shot rules).
STEP6P5_KERNEL_SRCS := tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_workerops.cu \
                       tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_sops.cu \
                       tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_coord.cu \
                       tests/st/core/step6p5/phase5a_step6p5_kernels/step6p5_layer_shape.cu
STEP6P5_TEST_TARGET := $(BUILD_DIR)/phase5a_step6p5_full_procedure_test

# Phase 5b Step 1 — host-side Hugging Face Qwen model-format adapter gate.
PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET := $(BUILD_DIR)/phase5b_step1_model_format_test

# Phase 5b — Qwen3.6-27B kernel-developer TUs + golden-driven runner.
# Add new kernel TUs to MODEL_WORKEROP_SRCS; nothing else in the Makefile changes.
MODEL_WORKEROP_SRCS := $(wildcard $(MODELS_DIR)/workerop/$(MODEL)/*.cu)

# Issue #188: the Qwen3.5 mixer/final-norm SOPs reuse the Qwen3.6-27B WorkerOP
# bodies (RmsNorm, GdnInputProj/ConvSiLU/ScanPrep/Scan/GateNorm, OutProjAccum,
# QkvProj, QkNormRope, FullAttnPrefill, FaOutProjAccum). A MODEL=qwen3_5_122b_moe
# build links exactly those TUs -- not the whole qwen3_6_27b_dense wildcard, which
# would also register the unrelated dense down_accum / attn_out_gate / dense_gemm /
# example ops the MoE path replaces.
QWEN36_MIXER_WORKEROP_SRCS := \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_input_proj.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_conv_silu.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_scan_prep.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_scan.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_gate_norm.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/gdn_out_proj_accum.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/qkv_proj.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/qk_norm_rope.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/full_attn_prefill.cu \
  $(MODELS_DIR)/workerop/qwen3_6_27b_dense/fa_out_proj_accum.cu
ifeq ($(MODEL),qwen3_5_122b_moe)
  MODEL_WORKEROP_SRCS += $(QWEN36_MIXER_WORKEROP_SRCS)
endif
QWEN27B_KERNEL_TEST_TARGET := $(BUILD_DIR)/qwen27b_kernel_test
QWEN35_MODEL_CONTRACT_TEST_TARGET := $(BUILD_DIR)/qwen35_model_contract_test
QWEN35_SOP_REGISTRATION_TEST_TARGET := $(BUILD_DIR)/qwen35_sop_registration_test

# Registered-SOP acceptance runner (./scripts/sdev.sh). Drop a SOP TU into
# models/sop/$(MODEL)/ and it is picked up by this wildcard — no Makefile edit.
MODEL_SOP_SRCS := $(wildcard $(MODELS_DIR)/sop/$(MODEL)/*.cu)
SOP_GATE_TEST_TARGET := $(BUILD_DIR)/sop_gate_test

# Python pipeline scaffold shared library (./scripts/pdev.sh). Declared HERE, not
# beside its link rule below: make expands a prerequisite when it parses the rule,
# so the `tapid-pyshim:` phony a few lines down would take an empty prerequisite
# and silently "succeed" without building anything.
PYSHIM_TARGET := $(BUILD_DIR)/libtapid_py.so
PROFILE_PYSHIM_TARGET := $(BUILD_DIR)/libtapid_profile_py.so
SOP_GATE_PROFILE_TEST_TARGET := $(BUILD_DIR)/sop_gate_profile_test
CORE_PROFILE_TEST_TARGET := $(BUILD_DIR)/core_profile_test
GRAPH_BUILDER_TEST_TARGET := $(BUILD_DIR)/graph_builder_test
PARALLEL_STRATEGIES_TEST_TARGET := $(BUILD_DIR)/parallel_strategies_test
RESULT_STORE_TEST_TARGET := $(BUILD_DIR)/result_store_test
GRAPH_RUNTIME_TEST_TARGET := $(BUILD_DIR)/graph_runtime_test
OP_BODY_BENCH_TARGET := $(BUILD_DIR)/op_body_bench
OP_BODY_CATALOG_TEST_TARGET := $(BUILD_DIR)/op_body_catalog_test

.PHONY: all clean parallel-strategies-test result-store-test op-body-bench op-body-catalog-test phase3-e2e phase4-e2e coord-e2e coord-registry-test tapid ipc-e2e expert-ffn-test datablock-test expert-weights-test expert-placement-test pipeline-test sop-test workerop-test runtime-shape-test group-runtime-test wheel-e2e-test movement-e2e-test sdk-test sdk-boundary-lint denseweight-gpu-test graph-builder-test graph-runtime-test test-phase5a-step5-source-contracts test-phase5a-step4p5-source-contracts test-contracts test-device-agent-contracts test-decoder-contracts test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source test-command-exercise-source test-phase3-e2e-source test-phase3c-source-contracts test-phase5a-step2-source-contracts test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts test-phase4-contracts test-phase4b-shutdown-contracts docker-test docker-shell phase5a-step6p5-test phase5b-step1-model-format-test qwen27b-kernel-test qwen35-model-contract-test qwen35-sop-registration-test sop-gate-test tapid-pyshim tapid-profile-pyshim core-profile-test test-phase5a-step6p5-source-contracts test-tile-strategy-host-contract test-graph-completion-order test-dynamic-production-cutover test-rectangle-worker-contract test-core-model-boundary test-phase1c5-rowreduce-contract test-phase1c6-node-ids-contract test-ring-capacity-contract test-python-unit

all: $(TARGET)
phase3-e2e: $(PHASE3_E2E_TARGET)
phase4-e2e: $(PHASE4_E2E_TARGET)
coord-e2e: $(COORD_E2E_TARGET)
coord-registry-test: $(COORD_REGISTRY_TEST_TARGET)
tapid: $(TAPID_TARGET)
ipc-e2e: $(IPC_E2E_TARGET)
expert-ffn-test: $(EXPERT_FFN_TEST_TARGET)
datablock-test: $(DATABLOCK_TEST_TARGET)
pipeline-test: $(PIPELINE_TEST_TARGET)
sop-test: $(SOP_TEST_TARGET)
workerop-test: $(WORKEROP_TEST_TARGET)
runtime-shape-test: $(RUNTIME_SHAPE_TEST_TARGET)
	$(RUNTIME_SHAPE_TEST_TARGET)
group-runtime-test: $(GROUP_RUNTIME_TEST_TARGET)
	$(GROUP_RUNTIME_TEST_TARGET)
wheel-e2e-test: $(WHEEL_E2E_TARGET)
movement-e2e-test: $(MOVEMENT_E2E_TARGET)




sdk-test: $(SDK_DROPIN_LAYER_SHAPE_TEST_TARGET) $(SDK_DROPIN_WORKEROP_TEST_TARGET) $(SDK_DROPIN_SOP_TEST_TARGET) $(SDK_DROPIN_COORD_TEST_TARGET) $(RUNTIME_API_TEST_TARGET)
denseweight-gpu-test: $(DENSEWEIGHT_GPU_TEST_TARGET)

phase5a-step6p5-test: $(STEP6P5_TEST_TARGET)
phase5b-step1-model-format-test: $(PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET)
qwen27b-kernel-test: $(QWEN27B_KERNEL_TEST_TARGET)
qwen35-model-contract-test: $(QWEN35_MODEL_CONTRACT_TEST_TARGET)
	$(QWEN35_MODEL_CONTRACT_TEST_TARGET)
qwen35-sop-registration-test: $(QWEN35_SOP_REGISTRATION_TEST_TARGET)
	$(QWEN35_SOP_REGISTRATION_TEST_TARGET)
sop-gate-test: $(SOP_GATE_TEST_TARGET)
sop-gate-profile-test: $(SOP_GATE_PROFILE_TEST_TARGET)
tapid-pyshim: $(PYSHIM_TARGET)
tapid-profile-pyshim: $(PROFILE_PYSHIM_TARGET)
core-profile-test: $(CORE_PROFILE_TEST_TARGET)
graph-builder-test: $(GRAPH_BUILDER_TEST_TARGET)
	$(GRAPH_BUILDER_TEST_TARGET)
# Issue #187: GPU-free lowering / plan-validation checks (builds and runs).
parallel-strategies-test: $(PARALLEL_STRATEGIES_TEST_TARGET)
	$(PARALLEL_STRATEGIES_TEST_TARGET)
# Issue #187 F3: host-only ResultStore replica-policy checks (no GPU).
result-store-test: $(RESULT_STORE_TEST_TARGET)
	$(RESULT_STORE_TEST_TARGET)
# Build only: this one launches kernels, so it runs under the node's GPU
# reservation via scripts/run_gates.sh, never straight off a make target.
graph-runtime-test: $(GRAPH_RUNTIME_TEST_TARGET)

# The developer SOP directory inherits the same public-header-only boundary as
# every other drop-in surface: a SOP TU that reaches into the scheduler is a
# gate failure, not a review comment.
test-tile-strategy-host-contract:
	python3 -m pytest -q tests/ut/python/test_no_legacy_tile_strategy_source.py

test-graph-completion-order:
	bash tests/ut/source_contracts/graph_completion_order_contract.sh

test-dynamic-production-cutover:
	bash tests/ut/source_contracts/dynamic_production_cutover_contract.sh

test-rectangle-worker-contract:
	bash tests/ut/source_contracts/rectangle_worker_contract.sh

test-core-model-boundary:
	bash tests/ut/source_contracts/core_model_boundary.sh

# python3 -m pytest over tests/ut/python (the Phase 6 destination of
# python/tests/, alongside tests/ut/python/real_weights/ from Phase 5). No
# PYTHONPATH: tests/ut/python/conftest.py puts <repo>/python and <repo> on
# sys.path itself. Keep every test active: a known failure needs a tracked fix,
# not a permanent collection-time deselection.

test-python-unit:
	python3 -m pytest -q -p no:cacheprovider tests/ut/python

test-phase1c5-rowreduce-contract:
	bash tests/ut/source_contracts/phase1c5_rowreduce_contract.sh

test-phase1c6-node-ids-contract:
	bash tests/ut/source_contracts/phase1c6_node_ids_contract.sh

test-ring-capacity-contract:
	bash tests/ut/source_contracts/ring_capacity_contract.sh

sdk-boundary-lint:
	bash tests/ut/source_contracts/sdk_boundary_lint.sh --extra-dropin-dir $(MODELS_DIR)/sop/$(MODEL)

test-phase5a-step4p5-source-contracts:
	bash tests/ut/source_contracts/phase5a_step4p5_source_contracts.sh

test-phase5a-step5-source-contracts:
	bash tests/ut/source_contracts/phase5a_step5_source_contracts.sh

test-phase5a-step6p5-source-contracts:
	bash tests/ut/source_contracts/phase5a_step6p5_source_contracts.sh

# Single-shot build with the test flag: nvcc compiles + device-links all sources in one
# invocation (-rdc=true), keeping flagged objects out of build/ so other targets are unaffected.
$(eval $(call LINK_SET,coord,$(COORD_E2E_TARGET),\
    $(call setobj,coord,$(COORD_LIB_CU_SRCS) $(CPP_SRCS) $(COORD_E2E_SRC))))
$(eval $(call LINK_SET,coord,$(COORD_REGISTRY_TEST_TARGET),\
    $(call setobj,coord,$(COORD_LIB_CU_SRCS) $(CPP_SRCS) $(COORD_REGISTRY_TEST_SRC))))

# Expert-FFN kernel test: compile the test + the kernel core together in one nvcc
# invocation (-rdc device-link is automatic for a single-call executable build).
$(EXPERT_FFN_TEST_TARGET): tests/ut/models/expert_ffn_test.cu $(MODELS_DIR)/workerop/common/expert_ffn.cu $(SRC_DIR)/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# DataBlock substrate gate: test only (headers are self-contained; no daemon objects).
$(DATABLOCK_TEST_TARGET): tests/ut/core/datablock_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Pipeline gate (Step 2). Gate A is host-only (validator/builder/unroll/ABI). Gate B runs the
# real daemons via HostScheduler and reads the per-issue-round trace ring, so the target builds
# all lib sources single-shot with -DTAPID_TEST_PIPELINE_TRACE (coord-e2e pattern: flagged
# objects never land in build/, production targets unaffected). Gate B is runtime-gated on GPUs.
PIPELINE_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(COMMON_WORKEROP_SRCS)
$(eval $(call LINK_SET,trace,$(PIPELINE_TEST_TARGET),\
    $(call setobj,trace,$(PIPELINE_LIB_CU_SRCS) $(CPP_SRCS) tests/st/core/pipeline_test.cu)))

SOP_TEST_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/tapid_main.cu $(MODELS_DIR)/sop/common/builtin_sops.cu,$(CU_SRCS)) $(COMMON_WORKEROP_SRCS)
$(eval $(call LINK_SET,trace,$(SOP_TEST_TARGET),\
    $(call setobj,trace,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/st/core/sop_test.cu tests/st/core/sop_test_sops.cu)))

# Registered-SOP acceptance runner. Same lib/flag set as sop_test (no builtins, so
# the registrar path is the only source of SOPs) plus the Step-3 gate SOPs — which
# is what lets a case row reuse an existing gate — plus every developer SOP TU.
$(eval $(call LINK_SET,sopdev,$(SOP_GATE_TEST_TARGET),\
    $(call setobj,sopdev,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/st/models/sop_gate_test.cu tests/st/core/sop_test_sops.cu $(MODEL_SOP_SRCS) $(MODEL_WORKEROP_SRCS))))

# Python pipeline scaffold (./scripts/pdev.sh). Shared library over the flat C ABI
# in src/core/host_side/pyshim.cu; python drives it with ctypes and owns the weights.
#
# TU set = sop_gate_test's, with the entrypoint TU swapped:
#   tests/st/models/sop_gate_test.cu is OUT (it owns main() and a C++ case table), and
#   src/core/host_side/pyshim.cu is IN — the boundary itself. pyshim.cu lives under
#   src/tapid/, which CU_SRCS does not wildcard, so it cannot leak into any
#   other target.
#
# That is the WHOLE difference. Since the sopdev rule above grew
# $(MODEL_WORKEROP_SRCS), sop_gate_test and libtapid_py.so link an otherwise
# identical set — same daemons, same -D flags, same developer SOP and WorkerOP
# TUs — and differ only by that one file plus the -fPIC in SETFLAGS_pyshim.
# Keep it that way: the equivalence is what makes "pdev.sh <case> agrees with
# sdev.sh <case>" a real check rather than two runners that both emit numbers.
#
# (Both targets link models/workerop/$(MODEL)/*.cu because a SOP's stages routinely name
# bodies that live there — the GDN SOP's stage 0 is qwen27b::op::RmsNorm from
# models/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu. Before that landed, such a SOP resolved
# its stages to nothing under sdev.sh. See scripts/README.md §2 for the full
# source-to-binary matrix.)
PYSHIM_SRCS   := $(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/st/core/sop_test_sops.cu \
                 $(MODEL_SOP_SRCS) $(MODEL_WORKEROP_SRCS) $(SRC_DIR)/core/host_side/pyshim.cu
$(eval $(call LINK_SHARED,pyshim,$(PYSHIM_TARGET),$(call setobj,pyshim,$(PYSHIM_SRCS))))
$(eval $(call LINK_SHARED,profilepy,$(PROFILE_PYSHIM_TARGET),$(call setobj,profilepy,$(PYSHIM_SRCS))))

# Issue #122 per-SOP profile runner: sop_gate_test rebuilt with the
# sopgate_profile flag set (TAPID_TEST_CORE_PROFILE on, no -fPIC, no
# TOKEN_BUFFERS override) so --profile-bin can dump a raw CoreProfile blob per
# SOP. Source set is identical to sop_gate_test (sopdev), only the SETFLAGS
# change.
SOP_GATE_PROFILE_SRCS := $(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/st/models/sop_gate_test.cu tests/st/core/sop_test_sops.cu $(MODEL_SOP_SRCS) $(MODEL_WORKEROP_SRCS)
$(eval $(call LINK_SET,sopgate_profile,$(SOP_GATE_PROFILE_TEST_TARGET),$(call setobj,sopgate_profile,$(SOP_GATE_PROFILE_SRCS))))

$(CORE_PROFILE_TEST_TARGET): tests/ut/core/core_profile_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DTAPID_TEST_CORE_PROFILE $< -o $@

$(PARALLEL_STRATEGIES_TEST_TARGET): tests/ut/core/parallel_strategies_test.cu \
		$(SRC_DIR)/core/shared/registries.cu $(SRC_DIR)/core/shared/parallel_strategies.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Issue #187 F3: host-only ResultStore test — link the store TU directly, no
# daemon/GPU objects (result_store.cu has no CUDA calls).
$(RESULT_STORE_TEST_TARGET): tests/ut/core/result_store_test.cu \
		$(SRC_DIR)/core/host_side/result_store.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(GRAPH_BUILDER_TEST_TARGET): tests/ut/core/graph_builder_test.cu $(SRC_DIR)/core/shared/registries.cu \
		$(MODELS_DIR)/sop/common/builtin_sops.cu $(COMMON_WORKEROP_SRCS) $(MODEL_WORKEROP_SRCS) \
		models/sop/qwen3_6_27b_dense/gdn_sop.cu models/sop/qwen3_6_27b_dense/fa_sop.cu \
		models/sop/qwen3_6_27b_dense/mlp_sop.cu models/sop/qwen3_6_27b_dense/final_norm_sop.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Same standalone shape as graph-builder-test plus the graph runtime TU: the
# whole point of the S1 ABI is that InitBatch needs no daemon to run.
$(GRAPH_RUNTIME_TEST_TARGET): tests/ut/core/graph_runtime_test.cu \
		$(SRC_DIR)/core/device_side/daemon/graph_orchestration.cu $(SRC_DIR)/core/shared/registries.cu \
		$(MODELS_DIR)/workerop/common/expert_ffn.cu models/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu \
		models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu models/sop/qwen3_6_27b_dense/mlp_sop.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(WORKEROP_TEST_TARGET): tests/ut/core/workerop_test.cu $(SRC_DIR)/core/shared/registries.cu \
		$(SRC_DIR)/core/shared/parallel_strategies.cu $(MODELS_DIR)/workerop/common/expert_ffn.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(RUNTIME_SHAPE_TEST_TARGET): tests/ut/core/runtime_shape_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/runtime_shape_test.cu -o $@

$(GROUP_RUNTIME_TEST_TARGET): tests/ut/core/group_runtime_test.cu $(SRC_DIR)/core/shared/registries.cu \
		$(MODELS_DIR)/workerop/common/expert_ffn.cu models/workerop/qwen3_6_27b_dense/rmsnorm_workerop.cu \
		models/workerop/qwen3_6_27b_dense/down_accum_workerop.cu models/sop/qwen3_6_27b_dense/mlp_sop.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Step 4.5 Tier 1: sop-test pattern (no production builtins — the SDK-pure developer TU
# supplies all SOPs/WorkerOPs) + N_WORK_SLABS=9 so >= 2 batches can hold reservations.
WHEEL_E2E_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/tapid_main.cu $(MODELS_DIR)/sop/common/builtin_sops.cu,$(CU_SRCS)) $(COMMON_WORKEROP_SRCS)
$(eval $(call LINK_SET,wheel,$(WHEEL_E2E_TARGET),\
    $(call setobj,wheel,$(WHEEL_E2E_LIB_CU_SRCS) $(CPP_SRCS) tests/st/core/wheel_e2e_test.cu tests/st/core/wheel_e2e_sops.cu)))

# Step 4.5 Tiers 2/3: full runtime + the SDK-pure movement vocabulary (same pattern as
# wheel-e2e-test). Trace flag for the boundary-lineage asserts; slab knob for concurrency.
$(eval $(call LINK_SET,wheel,$(MOVEMENT_E2E_TARGET),\
    $(call setobj,wheel,$(WHEEL_E2E_LIB_CU_SRCS) $(CPP_SRCS) tests/st/core/movement_e2e_test.cu tests/st/core/wheel_e2e_sops.cu)))

# Phase 5a Step 6 — layer-shape template SDK drop-in (host-only registry; no
# daemon objects, no GPU launch). Single-shot with the g_layer_shapes[] table
# owner in src/tapid/. The drop-in TU includes only tapid/layer_shape.cuh.
$(SDK_DROPIN_LAYER_SHAPE_TEST_TARGET): tests/ut/core/sdk/sdk_dropin_layer_shape_test.cu src/core/host_side/tapid_layer_shape.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5a Step 6 — WorkerOP/SOP/coord drop-in registration smokes. Single-shot
# with src/core/shared/registries.cu (Registrar ctor + RegistryList + HostSopFor). No GPU
# launch; the drop-in TU includes only the matching tapid/*.cuh public header.
$(SDK_DROPIN_WORKEROP_TEST_TARGET): tests/ut/core/sdk/sdk_dropin_workerop_test.cu src/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(SDK_DROPIN_SOP_TEST_TARGET): tests/ut/core/sdk/sdk_dropin_sop_test.cu src/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(SDK_DROPIN_COORD_TEST_TARGET): tests/ut/core/sdk/sdk_dropin_coord_test.cu src/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5a Step 6 — runtime facade smoke (full lib + the new facade/table TUs
# under src/tapid/; excludes the tapid_main.cu entrypoint). GPU test: load_model,
# coord control, dump_config, feed/gather. No public set_program call (D6.7).
RUNTIME_API_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(COMMON_WORKEROP_SRCS) $(SRC_DIR)/core/host_side/tapid_runtime.cu $(SRC_DIR)/core/host_side/tapid_layer_shape.cu
# Flagless: reuse the production objects in build/ rather than a private copy.
NONE_LIB_OBJS := $(LIB_CU_OBJS) $(CPP_OBJS) $(BUILD_DIR)/tapid_runtime.o $(BUILD_DIR)/tapid_layer_shape.o
$(eval $(call LINK_SET,none,$(RUNTIME_API_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(BUILD_DIR)/runtime_api_test.o))

$(eval $(call LINK_SET,none,$(DENSEWEIGHT_GPU_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(BUILD_DIR)/denseweight_gpu_test.o))

# Phase 5a Step 6.5 — thorough SDK + runtime procedure (DESIGN_step6p5). Single-shot
# with the full lib (excludes the tapid_main.cu entrypoint) + the tapid facade/table TUs
# + the SDK-only developer directory (workerops/sops/coord/layer_shape). Built with
# the trace flag (harness-only boundary/coord diagnostics), the work-slab knob
# (>= 2 concurrent batch reservations), and the test-coord flag (DirectWriteIntent
# cookie/counter witness + the test injection path that fires the developer
# protocols). GPU test: load_model, feed/gather with CPU oracle, coordination
# control + injection, perf guard.
$(eval $(call LINK_SET,full,$(STEP6P5_TEST_TARGET),\
    $(call setobj,full,$(RUNTIME_API_LIB_CU_SRCS) $(CPP_SRCS) $(STEP6P5_KERNEL_SRCS) tests/st/core/step6p5/phase5a_step6p5_full_procedure_test.cu)))

$(PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET): tests/ut/models/phase5b_step1_model_format_test.cu models/model_assembly/qwen3_6_27b_dense/hf_format.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5b — Qwen3.6-27B golden-driven kernel gate. Single-shot compile of the
# developer kernel TUs plus the runner. This is the binary interns iterate on;
# see doc/.../HOWTO_run_kernels.md.
$(QWEN35_MODEL_CONTRACT_TEST_TARGET): tests/ut/models/qwen35_model_contract_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(QWEN35_SOP_REGISTRATION_TEST_TARGET): tests/ut/models/qwen35_sop_registration_test.cu \
        src/core/shared/registries.cu \
        models/sop/qwen3_5_122b_moe/mixer_sops.cu \
        models/sop/qwen3_5_122b_moe/router_topk_sop.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(eval $(call LINK_SET,none,$(QWEN27B_KERNEL_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(patsubst %,$(BUILD_DIR)/%.o,$(basename $(notdir $(MODEL_WORKEROP_SRCS)))) \
    $(BUILD_DIR)/qwen27b_kernel_test.o))

# Time the registered production Qwen GEMM bodies at arbitrary job rectangles.
# This is a calibration tool, not a gate.
op-body-bench: $(OP_BODY_BENCH_TARGET)
$(eval $(call LINK_SET,none,$(OP_BODY_BENCH_TARGET),\
    $(NONE_LIB_OBJS) $(patsubst %,$(BUILD_DIR)/%.o,$(basename $(notdir $(MODEL_WORKEROP_SRCS)))) \
    $(BUILD_DIR)/op_body_bench.o))

# Host-side contract check for the benchmark operation catalog (no CUDA launch).
op-body-catalog-test: $(OP_BODY_CATALOG_TEST_TARGET)
$(OP_BODY_CATALOG_TEST_TARGET): tests/ut/models/op_body_catalog_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(LIB_CU_OBJS) $(TAPID_TEST_MAIN_OBJ) $(CPP_OBJS) $(DLINK_OBJ)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

# compile CUDA files from src/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA files from models/workerop/common/
$(BUILD_DIR)/%.o: $(MODELS_DIR)/workerop/common/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA files from models/sop/common/ (the in-tree Legacy/TestA/TestB
# SOP registrations, formerly src/sops_builtin.cu — see the SOP_COMMON_SRCS
# comment above for why it is folded into CU_SRCS/CU_OBJS).
$(BUILD_DIR)/%.o: $(MODELS_DIR)/sop/common/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA files from the core tree (src/core/{shared,host_side,device_side/{daemon,worker},apps}/).
# One pattern rule per directory, same shape as the models/workerop/common/ rule
# above, so objects land flat in build/ by basename (see CU_OBJS).
$(BUILD_DIR)/%.o: $(SRC_DIR)/core/shared/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/core/host_side/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/core/device_side/daemon/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/core/device_side/worker/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# tapid_main.cu's new home; kept as its own rule (like tapid/ below) since it is
# never part of CU_SRCS / the vpath search (it is the one entrypoint object, added
# only via ENTRY_OBJS/TAPID_MAIN_OBJ, never through the plain library object set).
$(BUILD_DIR)/%.o: $(SRC_DIR)/core/apps/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA integration runners from tests/st/core/ (tapid_test_main.o,
# ipc_e2e_runner.o, phase3_e2e_runner.o, phase4_e2e_runner.o, plus
# runtime_api_test.o / denseweight_gpu_test.o pulled in via LINK_SET(none, ...)
# above) — these are the flat build/ objects that still come from a single .cu
# rather than a whole-source-list single-shot compile.
$(BUILD_DIR)/%.o: tests/st/core/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA integration runners from tests/ut/models/ (qwen27b_kernel_test.o,
# pulled in via LINK_SET(none, ...) above for op-body-bench and
# qwen27b-kernel-test).
$(BUILD_DIR)/%.o: tests/ut/models/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile the tapid facade/table TUs into the flagless set
$(BUILD_DIR)/%.o: $(SRC_DIR)/tapid/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile the Qwen kernel-developer TUs into the flagless set
$(BUILD_DIR)/%.o: $(MODELS_DIR)/workerop/$(MODEL)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: scripts/benchmark/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile C++ files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -x c++ -c $< -o $@

# device link step (required with -rdc=true across multiple .cu files)
# Only the self-test app entrypoint (tapid_test_main.o); excludes tapid_main.o.
$(DLINK_OBJ): $(LIB_CU_OBJS) $(TAPID_TEST_MAIN_OBJ) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

# tapid service daemon — links the tapid_main entrypoint, not tapid_test_main.o
$(TAPID_DLINK): $(LIB_CU_OBJS) $(TAPID_MAIN_OBJ) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

$(TAPID_TARGET): $(LIB_CU_OBJS) $(CPP_OBJS) $(TAPID_MAIN_OBJ) $(TAPID_DLINK)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

# IPC end-to-end runner (in-process server + raw-socket client)
$(IPC_E2E_DLINK): $(LIB_CU_OBJS) $(IPC_E2E_OBJ) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

$(IPC_E2E_TARGET): $(LIB_CU_OBJS) $(CPP_OBJS) $(IPC_E2E_OBJ) $(IPC_E2E_DLINK)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

$(PHASE3_E2E_DLINK): $(LIB_CU_OBJS) $(PHASE3_E2E_OBJ) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

$(PHASE3_E2E_TARGET): $(LIB_CU_OBJS) $(CPP_OBJS) $(PHASE3_E2E_OBJ) $(PHASE3_E2E_DLINK)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

$(PHASE4_E2E_DLINK): $(LIB_CU_OBJS) $(PHASE4_E2E_OBJ) $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

$(PHASE4_E2E_TARGET): $(LIB_CU_OBJS) $(CPP_OBJS) $(PHASE4_E2E_OBJ) $(PHASE4_E2E_DLINK)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

DOCKER_IMAGE := tapid-build
DOCKER_ARCH  ?= sm_80

docker-test:
	docker build --platform linux/amd64 --build-arg ARCH=$(DOCKER_ARCH) -t $(DOCKER_IMAGE) .

docker-shell:
	docker run --rm -it --platform linux/amd64 -v "$(CURDIR):/work" -w /work \
	    nvidia/cuda:12.3.1-devel-ubuntu22.04 bash

clean:
	rm -rf $(BUILD_DIR)

test-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/phase3_contracts.cu -o $(BUILD_DIR)/phase3_contracts
	$(BUILD_DIR)/phase3_contracts

test-device-agent-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/phase3_device_agent_contracts.cu -o $(BUILD_DIR)/phase3_device_agent_contracts
	$(BUILD_DIR)/phase3_device_agent_contracts

test-decoder-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/phase3_decoder_contracts.cu -o $(BUILD_DIR)/phase3_decoder_contracts
	$(BUILD_DIR)/phase3_decoder_contracts

test-host-command-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/phase3_host_command_contracts.cu -o $(BUILD_DIR)/phase3_host_command_contracts
	$(BUILD_DIR)/phase3_host_command_contracts

test-daemon-layout:
	@if grep -nE 'N_WORKERS_PER_DEVICE[[:space:]]*[+][[:space:]]*7|role[[:space:]]*-[[:space:]]*7|N[+]6|blockIdx.x[[:space:]]*-[[:space:]]*7' src/core/host_side/device_agent.cu include/core/host_side/device_agent.cuh include/core/device_side/worker/workers.cuh README.md; then \
		echo "hardcoded daemon block count remains"; exit 1; \
	fi

test-jobissuer-pipeline-source:
	@grep -q 'ReadPipelineSnapshot' src/core/device_side/daemon/scheduler_daemons.cu
	@grep -q 'pipeline_snapshot.stages' src/core/device_side/daemon/scheduler_daemons.cu

test-command-exercise-source: test-phase3-e2e-source

test-phase3-e2e-source:
	@grep -q 'phase3-e2e' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_EXERCISE_COMMANDS' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_UPDATE_TWOSTAGE' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'set_pipeline' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'update_directive' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_SWITCH_DRAIN' tests/st/core/phase3_e2e_runner.cu
	@grep -q 'pipeline-switch-drain' tests/st/core/phase3_e2e_runner.cu
	@if grep -q 'TAPID_PHASE3_' tests/st/core/tapid_test_main.cu; then \
		echo "Phase 3 E2E probes must not live in tests/st/core/tapid_test_main.cu"; exit 1; \
	fi

test-phase3c-source-contracts:
	bash tests/ut/source_contracts/phase3c_source_contracts.sh

test-phase5a-step2-source-contracts:
	bash tests/ut/source_contracts/phase5a_step2_source_contracts.sh

test-phase5a-step3-source-contracts:
	bash tests/ut/source_contracts/phase5a_step3_source_contracts.sh

test-phase5a-step4-source-contracts:
	bash tests/ut/source_contracts/phase5a_step4_source_contracts.sh

test-phase4-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/ut/core/phase4_contracts.cu -o $(BUILD_DIR)/phase4_contracts
	$(BUILD_DIR)/phase4_contracts

test-phase4b-shutdown-contracts:
	bash tests/ut/source_contracts/phase4b_shutdown_contracts.sh

test-phase4-e2e-source:
	@grep -q 'phase4-e2e' tests/st/core/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_DEFAULTS' tests/st/core/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_ROUND_TRIP' tests/st/core/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_ZERO_REJECT' tests/st/core/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_HOTSPOT_THRESHOLD' tests/st/core/phase4_e2e_runner.cu
	@grep -q 'update_config' tests/st/core/phase4_e2e_runner.cu

# Issue #188 standalone host/model gates.
EXPERT_WEIGHTS_TEST_TARGET := $(BUILD_DIR)/expert_weights_test
EXPERT_PLACEMENT_TEST_TARGET := $(BUILD_DIR)/expert_placement_test
ROUTER_TOPK_TEST_TARGET := $(BUILD_DIR)/router_topk_test

MOE_EXPERT_TEST_TARGET := $(BUILD_DIR)/moe_expert_test
CORE_EP_TEST_TARGET := $(BUILD_DIR)/core_ep_test
CORE_EP_DETERMINISM_TEST_TARGET := $(BUILD_DIR)/core_ep_determinism_test

.PHONY: core-ep-test core-ep-determinism-test
core-ep-test: $(CORE_EP_TEST_TARGET)
core-ep-determinism-test: $(CORE_EP_DETERMINISM_TEST_TARGET)

$(CORE_EP_TEST_TARGET): tests/ut/core/core_ep_test.cu $(SRC_DIR)/core/shared/core_ep_sops.cu \
        $(SRC_DIR)/core/shared/registries.cu $(SRC_DIR)/core/shared/parallel_strategies.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(CORE_EP_DETERMINISM_TEST_TARGET): tests/ut/core/core_ep_determinism_test.cu $(SRC_DIR)/core/shared/core_ep_sops.cu \
        $(SRC_DIR)/core/shared/registries.cu $(SRC_DIR)/core/shared/parallel_strategies.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

.PHONY: moe-expert-test
moe-expert-test: $(MOE_EXPERT_TEST_TARGET)

$(MOE_EXPERT_TEST_TARGET): tests/ut/models/moe_expert_test.cu $(MODELS_DIR)/workerop/common/expert_ffn.cu $(MODELS_DIR)/workerop/qwen3_5_122b_moe/moe_expert.cu $(MODELS_DIR)/sop/qwen3_5_122b_moe/moe_expert_sop.cu $(SRC_DIR)/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

.PHONY: expert-placement-test router-topk-test
expert-weights-test: $(EXPERT_WEIGHTS_TEST_TARGET)
expert-placement-test: $(EXPERT_PLACEMENT_TEST_TARGET)
router-topk-test: $(ROUTER_TOPK_TEST_TARGET)

$(EXPERT_WEIGHTS_TEST_TARGET): tests/ut/models/expert_weights_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(EXPERT_PLACEMENT_TEST_TARGET): tests/ut/models/expert_placement_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(ROUTER_TOPK_TEST_TARGET): tests/ut/models/router_topk_test.cu \
		models/workerop/qwen3_5_122b_moe/router_topk.cu $(SRC_DIR)/core/shared/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

.PHONY: feed-targets-host-test
feed-targets-host-test: | $(BUILD_DIR)
	$(CXX) -std=c++17 $(INC_FLAGS) tests/ut/core/feed_targets_host_test.cpp -o $(BUILD_DIR)/feed_targets_host_test
	$(BUILD_DIR)/feed_targets_host_test

# Host-only replica selection gate; assertions remain enabled even in release builds.
.PHONY: ep-replica-host-test
HOST_CXX ?= c++
ep-replica-host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CXX) -std=c++17 -O2 -UNDEBUG -Iinclude tests/ut/core/ep_replica_host_test.cpp -o $(BUILD_DIR)/ep_replica_host_test
	$(BUILD_DIR)/ep_replica_host_test

.PHONY: moe-clock-probe
moe-clock-probe:
	@mkdir -p $(BUILD_DIR)
	$(NVCC) -std=c++17 -arch=$(ARCH) -shared -Xcompiler -fPIC tools/moe_clock_probe.cu -o $(BUILD_DIR)/libmoe_clock.so

ifeq ($(MOE_HF_FFN),1)
  $(info MOE_HF_FFN=1: opt-in arithmetic calibrated for sm80 / Torch 2.6 FP32; revalidate accuracy and cost on other platforms.)
endif

.PHONY: qwen35-topk-host-test
qwen35-topk-host-test:
	@mkdir -p $(BUILD_DIR)
	$(HOST_CXX) -std=c++17 -O2 -UNDEBUG -I. tests/ut/models/qwen35_topk_host_test.cpp -o $(BUILD_DIR)/qwen35_topk_host_test
	$(BUILD_DIR)/qwen35_topk_host_test
