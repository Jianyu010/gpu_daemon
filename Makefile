NVCC := nvcc
SRC_DIR := src
INC_DIR := include
BUILD_DIR := build

ARCH ?= sm_80
DEBUG ?= 0

INC_FLAGS := -I$(INC_DIR)
STD_FLAGS := -std=c++17
ARCH_FLAGS := -arch=$(ARCH)
RDC_FLAGS := -rdc=true

ifeq ($(DEBUG),1)
  OPT_FLAGS := -O0 -g -G -lineinfo
else
  OPT_FLAGS := -O2
endif

WARN_FLAGS :=
NVCC_FLAGS := $(INC_FLAGS) $(STD_FLAGS) $(OPT_FLAGS) $(ARCH_FLAGS) $(RDC_FLAGS) $(WARN_FLAGS)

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
HEADERS := $(shell find $(INC_DIR) -name '*.cuh' -o -name '*.h')
# Recipes below pass $(NVCC_INPUTS) instead of $^: the header prerequisites exist to
# trigger a rebuild, and nvcc must not be handed a .cuh ("nvcc fatal: Don't know what
# to do with 'include/func_registry.cuh'"). Recursive '=' so it expands per recipe.
NVCC_INPUTS = $(filter-out $(HEADERS),$^)

CU_SRCS      := $(wildcard $(SRC_DIR)/*.cu)
KERNEL_SRCS  := $(wildcard $(SRC_DIR)/kernels/*.cu)
CPP_SRCS     := $(wildcard $(SRC_DIR)/*.cpp)
CU_OBJS      := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS))
KERNEL_OBJS  := $(patsubst $(SRC_DIR)/kernels/%.cu,$(BUILD_DIR)/%.o,$(KERNEL_SRCS))
CPP_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
ALL_CU_OBJS  := $(CU_OBJS) $(KERNEL_OBJS)
# Entrypoint objects each define main(); never link more than one into a binary.
ENTRY_OBJS   := $(BUILD_DIR)/main.o $(BUILD_DIR)/tapid_main.o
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
SETS := coord trace wheel full sopdev pyshim profilepy sopgate_profile gemmexp gemmexp_profile gemvexp gemvexp_profile
SETFLAGS_coord := -DTAPID_TEST_COORD
SETFLAGS_trace := -DTAPID_TEST_PIPELINE_TRACE
SETFLAGS_wheel := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9
SETFLAGS_full  := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=9 -DTAPID_TEST_COORD
SETFLAGS_sopdev := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4
# Same -D set as `trace` (so libtapid_py.so and sop_gate_test agree on every ABI
# struct) plus -fPIC, which a shared library needs on every object AND on the
# device-link object. It rides in SETFLAGS rather than in a new rule because
# OBJSET_RULES already threads SETFLAGS through both compile patterns.
#
# 0-coordination A/B: set PREFILL_COORD_DAEMONS=0 to drop the four coord daemons
# (CoordRequester/CoordRequestTracker/CoordProvider/CoordGrantTracker) from the
# prefill shared libraries at compile time. Default 1 keeps them, so a plain
# build is unchanged. See omni_entry in device_agent.cu for the block-layout
# swap under TAPID_TEST_NO_COORD_DAEMONS (6 daemons -> 2).
# Worker-count sweep for the prefill shared libraries. N_WORKERS_PER_DEVICE
# defaults to 80 (include/config.cuh); this wires -DTAPID_TEST_WORKERS so a
# make-level override works. Co-residency: omni_entry is __launch_bounds__(256,1),
# so workers + daemons must stay at or under the SM count (L20 = 92 SMs -> <=86
# with 6 coord daemons, <=90 with 2). One build point per value; change forces a
# recompile (objects do not track flag changes).
PREFILL_WORKERS ?= 80
PREFILL_COORD_DAEMONS ?= 1
ifeq ($(PREFILL_COORD_DAEMONS),0)
  PREFILL_DAEMON_FLAG := -DTAPID_TEST_NO_COORD_DAEMONS
else
  PREFILL_DAEMON_FLAG :=
endif
SETFLAGS_pyshim := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_WORK_SLABS=4 -DTAPID_TEST_TOKEN_BUFFERS=2 -Xcompiler -fPIC -DTAPID_TEST_WORKERS=$(PREFILL_WORKERS) $(PREFILL_DAEMON_FLAG)
SETFLAGS_profilepy := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_CORE_PROFILE -DTAPID_TEST_WORK_SLABS=4 -DTAPID_TEST_TOKEN_BUFFERS=2 -Xcompiler -fPIC -DTAPID_TEST_WORKERS=$(PREFILL_WORKERS) $(PREFILL_DAEMON_FLAG)
# Issue #122 per-SOP profile runner: sop_gate_test rebuilt as an EXECUTABLE
# (no -fPIC, no TOKEN_BUFFERS override) with TAPID_TEST_CORE_PROFILE on, so the
# --profile-bin door can dump a raw CoreProfile blob per SOP. Distinct from
# profilepy because executables don't need -fPIC, and we want the production
# N_TOKEN_BUFFER (so chain/residual cases use the real ring depth).
SETFLAGS_sopgate_profile := -DTAPID_TEST_PIPELINE_TRACE -DTAPID_TEST_CORE_PROFILE -DTAPID_TEST_WORK_SLABS=4
# Chained-GEMM orchestration experiment (branch experiment_GEMM_kernel_vs_TAPID).
# Deliberately PRODUCTION-shaped: no trace flag, no profile flag, no register cap
# -- the only -D here reshape the CARRIER so a square 8192-row activation fits.
#   TOKEN_COL_CAP 17408 -> 8192   square carrier; block is 8192*8192*4 = 256 MiB
#   N_ROWS_BUFFER  1024 -> 8192   an 8K-row batch is the whole point
#   MAX_JOBS_PER_STAGE 2048 -> 4096   64 row groups x 64 col groups = 4096 tiles
#   kMaxStagesPerNode 7 -> 8      the 8-GEMM chain used for the slope fit
#   kMaxEdgesPerNode 272 -> 32768 FullBarrier emits rows^2 edges per boundary:
#                                 7 boundaries x 64 x 64 = 28672
#   N_WORK_SLABS 3 -> 4           2 ping-pong interiors + headroom
# TAPID_EXPERIMENT_GEMM_CHAIN relaxes ONE Qwen carrier precondition
# (TOKEN_COL_CAP >= kIntermediate), which no stage in this binary can violate.
# Worker count and daemon set are sweepable from the command line:
#   make GEMMEXP_WORKERS=126 GEMMEXP_COORD_DAEMONS=0 gemm-chain-bench
# omni_entry is __launch_bounds__(256,1), so workers + daemons must stay at or
# under the SM count; the launch prints the co-residency check.
GEMMEXP_WORKERS ?= 80
GEMMEXP_COORD_DAEMONS ?= 1
ifeq ($(GEMMEXP_COORD_DAEMONS),0)
  GEMMEXP_DAEMON_FLAG := -DTAPID_TEST_NO_COORD_DAEMONS
else
  GEMMEXP_DAEMON_FLAG :=
endif

# Co-residency knob: minimum CTAs per SM that ptxas must make omni_entry fit.
# 1 = today (254 registers, 1 CTA/SM). 2 caps it at 128 registers/thread.
GEMMEXP_MIN_BLOCKS ?= 1
# Hard register cap for every TU in the set. Needed alongside GEMMEXP_MIN_BLOCKS>1:
# nvlink refuses an entry with max regcount N that can reach a __device__ function
# compiled above N, and the WorkerOP fn-pointer table makes EVERY registered body
# reachable from omni_entry whether or not this binary's SOPs name it.
GEMMEXP_MAXREG ?= 0
ifeq ($(GEMMEXP_MAXREG),0)
  GEMMEXP_MAXREG_FLAG :=
else
  GEMMEXP_MAXREG_FLAG := --maxrregcount=$(GEMMEXP_MAXREG)
endif

SETFLAGS_gemmexp := -DTAPID_EXPERIMENT_GEMM_CHAIN \
                    -DTAPID_TEST_WORKERS=$(GEMMEXP_WORKERS) \
                    -DTAPID_TEST_MIN_BLOCKS_PER_SM=$(GEMMEXP_MIN_BLOCKS) \
                    $(GEMMEXP_MAXREG_FLAG) \
                    $(GEMMEXP_DAEMON_FLAG) \
                    -DTAPID_TEST_TOKEN_COL_CAP=8192 \
                    -DTAPID_TEST_ROWS_BUFFER=8192 \
                    -DTAPID_TEST_MAX_JOBS_PER_STAGE=4096 \
                    -DTAPID_TEST_MAX_STAGES_PER_NODE=8 \
                    -DTAPID_TEST_MAX_EDGES_PER_NODE=32768 \
                    -DTAPID_TEST_WORK_SLABS=4
# Same carrier as gemmexp plus the in-tree core profiler, so the device can be
# asked where the wall clock went. Timings from THIS build are not comparable to
# the production one (the probes and the --maxrregcount that keeps the daemons
# at their uninstrumented register envelope both perturb scheduling) -- read it
# for the body-vs-idle SPLIT, and take absolute numbers from `gemmexp`.
SETFLAGS_gemmexp_profile := $(SETFLAGS_gemmexp) -DTAPID_TEST_CORE_PROFILE
# Chained-GEMV orchestration experiment (GEMV variant of gemmexp, same branch).
# Deliberately NEAR-PRODUCTION carrier: the GEMM run bumped five carrier
# constants to fit an 8192-row square activation; the GEMV run is rows=1, so
# it needs only TWO bumps, and otherwise runs at stock config -- a stronger
# result.
#   kMaxStagesPerNode 7->8   the 8-stage chain used for the slope fit
#   N_ROWS_BUFFER 1024->128 the graph is templated at the CARRIER envelope
#                            (N_ROWS_BUFFER rows), not at the batch shape, so
#                            the stock 1024 makes FullBarrier emit 8x8=64 edges
#                            per boundary (448 for the 8-stage chain), which
#                            exceeds stock kMaxEdgesPerNode=272. 128 is the
#                            smallest multiple of ROW_DIM_PER_BLOCK, which
#                            collapses the carrier row-group count to 1 ->
#                            1x1=1 edge per boundary -> 7 for the 8-stage
#                            chain, well under the stock 272. (The batch is
#                            rows=1 <= 128, so the slab only needs 1 row.)
#   TOKEN_COL_CAP stays stock 17408 (>= 8192; the qwen contract assert holds)
#   MAX_JOBS_PER_STAGE stays stock 2048 (>= 64 jobs at rows=1, COL=128)
#   kMaxEdgesPerNode stays stock 272 (>= 7 at the 1-row-group carrier)
# The ~294 ms host-API term of the GEMM run collapses to ~nothing here (32 KiB
# activation, not 256 MiB), which isolates the per-stage cost cleanly.
# TAPID_EXPERIMENT_GEMV_CHAIN enables only the occupancy co-residency print in
# device_agent.cu (it does NOT need the GEMM run's TOKEN_COL_CAP relaxation --
# stock 17408 already satisfies the qwen contract assert).
#
# Knobs (mirrors of the gemmexp ones):
#   GEMVEXP_WORKERS=N       TAPID_TEST_WORKERS (worker sweep; one build/point)
#   GEMVEXP_COORD_DAEMONS=0 drop the four coordination daemons
#   GEMVEXP_MIN_BLOCKS=N   __launch_bounds__ min-blocks/SM (2 forces 128 regs)
#   GEMVEXP_MAXREG=N       set-wide --maxrregcount
#   GEMVEXP_COL_TILE=N     TAPID_TEST_COL_DIM_PER_BLOCK -- the JOB-COUNT sweep
#                          (N/COL tile = jobs per stage: 128->64, 64->128,
#                          32->256, 16->512 jobs). All <=128 keep the carrier's
#                          WORKER_OP_MAX_SMEM_BYTES (40 KiB) unchanged.
GEMVEXP_WORKERS ?= 80
GEMVEXP_COORD_DAEMONS ?= 1
ifeq ($(GEMVEXP_COORD_DAEMONS),0)
  GEMVEXP_DAEMON_FLAG := -DTAPID_TEST_NO_COORD_DAEMONS
else
  GEMVEXP_DAEMON_FLAG :=
endif
GEMVEXP_MIN_BLOCKS ?= 1
GEMVEXP_MAXREG ?= 0
ifeq ($(GEMVEXP_MAXREG),0)
  GEMVEXP_MAXREG_FLAG :=
else
  GEMVEXP_MAXREG_FLAG := --maxrregcount=$(GEMVEXP_MAXREG)
endif
GEMVEXP_COL_TILE ?= 128
SETFLAGS_gemvexp := -DTAPID_EXPERIMENT_GEMV_CHAIN \
                    -DTAPID_TEST_WORKERS=$(GEMVEXP_WORKERS) \
                    -DTAPID_TEST_MIN_BLOCKS_PER_SM=$(GEMVEXP_MIN_BLOCKS) \
                    $(GEMVEXP_MAXREG_FLAG) \
                    $(GEMVEXP_DAEMON_FLAG) \
                    -DTAPID_TEST_MAX_STAGES_PER_NODE=8 \
                    -DTAPID_TEST_WORK_SLABS=4 \
                    -DTAPID_TEST_COL_DIM_PER_BLOCK=$(GEMVEXP_COL_TILE) \
                    -DTAPID_TEST_ROWS_BUFFER=128
# Same carrier as gemvexp plus the in-tree core profiler; read it for the
# body-vs-idle split, take absolute numbers from `gemvexp`.
SETFLAGS_gemvexp_profile := $(SETFLAGS_gemvexp) -DTAPID_TEST_CORE_PROFILE
SETFLAGS_none  :=
# The flagless set is build/ itself, already built for the production targets --
# runtime_api and qwen27b_kernel_test link those objects instead of recompiling them.

# vpath lets one pattern rule per set cover every source directory. Basenames are
# unique across these directories; a collision would silently build the wrong file.
vpath %.cu $(SRC_DIR) $(SRC_DIR)/kernels $(SRC_DIR)/tapid tests tests/phase5a_step6p5_kernels tests/qwen27b_ops tests/qwen27b_sops tests/gemm_chain tests/gemv_chain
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
$(BUILD_DIR)/o-profilepy/scheduler_daemons.o: $(SRC_DIR)/scheduler_daemons.cu | $(BUILD_DIR)/o-profilepy
	$(NVCC) $(NVCC_FLAGS) $(SETFLAGS_profilepy) --maxrregcount=112 $(DEPFLAGS) -c $< -o $@
$(BUILD_DIR)/o-sopgate_profile/scheduler_daemons.o: $(SRC_DIR)/scheduler_daemons.cu | $(BUILD_DIR)/o-sopgate_profile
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

# Phase 4.5 — tapid service daemon CLI
TAPID_MAIN_OBJ := $(BUILD_DIR)/tapid_main.o
TAPID_DLINK    := $(BUILD_DIR)/tapid_dlink.o
TAPID_TARGET   := $(BUILD_DIR)/tapid

IPC_E2E_SRCS   := tests/ipc_e2e_runner.cu
IPC_E2E_OBJ    := $(BUILD_DIR)/ipc_e2e_runner.o
IPC_E2E_DLINK  := $(BUILD_DIR)/ipc_e2e_dlink.o
IPC_E2E_TARGET := $(BUILD_DIR)/ipc_e2e_runner
PHASE3_E2E_SRCS   := tests/phase3_e2e_runner.cu
PHASE3_E2E_OBJ    := $(BUILD_DIR)/phase3_e2e_runner.o
PHASE3_E2E_DLINK  := $(BUILD_DIR)/phase3_e2e_dlink.o
PHASE3_E2E_TARGET := $(BUILD_DIR)/phase3_e2e_runner

PHASE4_E2E_SRCS   := tests/phase4_e2e_runner.cu
PHASE4_E2E_OBJ    := $(BUILD_DIR)/phase4_e2e_runner.o
PHASE4_E2E_DLINK  := $(BUILD_DIR)/phase4_e2e_dlink.o
PHASE4_E2E_TARGET := $(BUILD_DIR)/phase4_e2e_runner

# Phase 4B coord-registry E2E — built with -DTAPID_TEST_COORD so the TestEcho dummy is
# compiled in. Standalone single-shot compile (own flag set), so it never mixes objects
# with the flagless production targets above.
COORD_E2E_SRC     := tests/coord_registry_runner.cu
COORD_E2E_TARGET  := $(BUILD_DIR)/coord_registry_runner
COORD_REGISTRY_TEST_SRC := tests/coord_registry_test.cu
COORD_REGISTRY_TEST_TARGET := $(BUILD_DIR)/coord_registry_test
COORD_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/main.cu $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(KERNEL_SRCS)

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
# Step 6.5 target + developer-TU list (defined early so the phony alias below
# resolves; the build rule lives further down with the other single-shot rules).
STEP6P5_KERNEL_SRCS := tests/phase5a_step6p5_kernels/step6p5_workerops.cu \
                       tests/phase5a_step6p5_kernels/step6p5_sops.cu \
                       tests/phase5a_step6p5_kernels/step6p5_coord.cu \
                       tests/phase5a_step6p5_kernels/step6p5_layer_shape.cu
STEP6P5_TEST_TARGET := $(BUILD_DIR)/phase5a_step6p5_full_procedure_test

# Phase 5b Step 1 — host-side Hugging Face Qwen model-format adapter gate.
PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET := $(BUILD_DIR)/phase5b_step1_model_format_test

# Phase 5b — Qwen3.6-27B kernel-developer TUs + golden-driven runner.
# Add new kernel TUs to QWEN27B_KERNEL_SRCS; nothing else in the Makefile changes.
QWEN27B_KERNEL_SRCS := $(wildcard tests/qwen27b_ops/*.cu)
QWEN27B_KERNEL_TEST_TARGET := $(BUILD_DIR)/qwen27b_kernel_test

# Registered-SOP acceptance runner (./scripts/sdev.sh). Drop a SOP TU into
# tests/qwen27b_sops/ and it is picked up by this wildcard — no Makefile edit.
QWEN27B_SOP_SRCS := $(wildcard tests/qwen27b_sops/*.cu)
SOP_GATE_TEST_TARGET := $(BUILD_DIR)/sop_gate_test

# Chained-GEMM orchestration experiment. Same library set as sop_gate_test (no
# production builtins, so the only registered SOPs are this experiment's) plus
# the three TUs under tests/gemm_chain/.
GEMM_CHAIN_SRCS := tests/gemm_chain/gemm_chain_bench.cu \
                   tests/gemm_chain/gemm_chain_sop.cu \
                   tests/gemm_chain/gemm_chain_workerop.cu
GEMM_CHAIN_BENCH_TARGET := $(BUILD_DIR)/gemm_chain_bench
GEMM_CHAIN_PROFILE_TARGET := $(BUILD_DIR)/gemm_chain_profile

# Chained-GEMV orchestration experiment: the three TUs under tests/gemv_chain/.
GEMV_CHAIN_SRCS := tests/gemv_chain/gemv_chain_bench.cu \
                   tests/gemv_chain/gemv_chain_sop.cu \
                   tests/gemv_chain/gemv_chain_workerop.cu
GEMV_CHAIN_BENCH_TARGET := $(BUILD_DIR)/gemv_chain_bench
GEMV_CHAIN_PROFILE_TARGET := $(BUILD_DIR)/gemv_chain_profile

# Python pipeline scaffold shared library (./scripts/pdev.sh). Declared HERE, not
# beside its link rule below: make expands a prerequisite when it parses the rule,
# so the `tapid-pyshim:` phony a few lines down would take an empty prerequisite
# and silently "succeed" without building anything.
PYSHIM_TARGET := $(BUILD_DIR)/libtapid_py.so
PROFILE_PYSHIM_TARGET := $(BUILD_DIR)/libtapid_profile_py.so
SOP_GATE_PROFILE_TEST_TARGET := $(BUILD_DIR)/sop_gate_profile_test
CORE_PROFILE_TEST_TARGET := $(BUILD_DIR)/core_profile_test
GRAPH_BUILDER_TEST_TARGET := $(BUILD_DIR)/graph_builder_test
GRAPH_RUNTIME_TEST_TARGET := $(BUILD_DIR)/graph_runtime_test

.PHONY: all clean phase3-e2e phase4-e2e coord-e2e coord-registry-test tapid ipc-e2e expert-ffn-test datablock-test pipeline-test sop-test workerop-test runtime-shape-test wheel-e2e-test movement-e2e-test sdk-test sdk-boundary-lint denseweight-gpu-test graph-builder-test graph-runtime-test test-phase5a-step5-source-contracts test-phase5a-step4p5-source-contracts test-contracts test-device-agent-contracts test-decoder-contracts test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source test-command-exercise-source test-phase3-e2e-source test-phase3c-source-contracts test-phase5a-step2-source-contracts test-phase5a-step3-source-contracts test-phase5a-step4-source-contracts test-phase4-contracts test-phase4b-shutdown-contracts docker-test docker-shell phase5a-step6p5-test phase5b-step1-model-format-test qwen27b-kernel-test sop-gate-test gemm-chain-bench gemm-chain-profile tapid-pyshim tapid-profile-pyshim core-profile-test test-phase5a-step6p5-source-contracts test-tile-strategy-host-contract test-graph-completion-order gemv-chain-bench gemv-chain-profile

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
wheel-e2e-test: $(WHEEL_E2E_TARGET)
movement-e2e-test: $(MOVEMENT_E2E_TARGET)




sdk-test: $(SDK_DROPIN_LAYER_SHAPE_TEST_TARGET) $(SDK_DROPIN_WORKEROP_TEST_TARGET) $(SDK_DROPIN_SOP_TEST_TARGET) $(SDK_DROPIN_COORD_TEST_TARGET) $(RUNTIME_API_TEST_TARGET)
denseweight-gpu-test: $(DENSEWEIGHT_GPU_TEST_TARGET)

phase5a-step6p5-test: $(STEP6P5_TEST_TARGET)
phase5b-step1-model-format-test: $(PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET)
qwen27b-kernel-test: $(QWEN27B_KERNEL_TEST_TARGET)
sop-gate-test: $(SOP_GATE_TEST_TARGET)
gemm-chain-bench: $(GEMM_CHAIN_BENCH_TARGET)
gemm-chain-profile: $(GEMM_CHAIN_PROFILE_TARGET)
gemv-chain-bench: $(GEMV_CHAIN_BENCH_TARGET)
gemv-chain-profile: $(GEMV_CHAIN_PROFILE_TARGET)
sop-gate-profile-test: $(SOP_GATE_PROFILE_TEST_TARGET)
tapid-pyshim: $(PYSHIM_TARGET)
tapid-profile-pyshim: $(PROFILE_PYSHIM_TARGET)
core-profile-test: $(CORE_PROFILE_TEST_TARGET)
graph-builder-test: $(GRAPH_BUILDER_TEST_TARGET)
	$(GRAPH_BUILDER_TEST_TARGET)
# Build only: this one launches kernels, so it runs under the node's GPU
# reservation via scripts/run_gates.sh, never straight off a make target.
graph-runtime-test: $(GRAPH_RUNTIME_TEST_TARGET)

# The developer SOP directory inherits the same public-header-only boundary as
# every other drop-in surface: a SOP TU that reaches into the scheduler is a
# gate failure, not a review comment.
test-tile-strategy-host-contract:
	bash tests/tile_strategy_host_contract.sh

test-graph-completion-order:
	bash tests/graph_completion_order_contract.sh

sdk-boundary-lint:
	bash tests/sdk_boundary_lint.sh --extra-dropin-dir tests/qwen27b_sops

test-phase5a-step4p5-source-contracts:
	bash tests/phase5a_step4p5_source_contracts.sh

test-phase5a-step5-source-contracts:
	bash tests/phase5a_step5_source_contracts.sh

test-phase5a-step6p5-source-contracts:
	bash tests/phase5a_step6p5_source_contracts.sh

# Single-shot build with the test flag: nvcc compiles + device-links all sources in one
# invocation (-rdc=true), keeping flagged objects out of build/ so other targets are unaffected.
$(eval $(call LINK_SET,coord,$(COORD_E2E_TARGET),\
    $(call setobj,coord,$(COORD_LIB_CU_SRCS) $(CPP_SRCS) $(COORD_E2E_SRC))))
$(eval $(call LINK_SET,coord,$(COORD_REGISTRY_TEST_TARGET),\
    $(call setobj,coord,$(COORD_LIB_CU_SRCS) $(CPP_SRCS) $(COORD_REGISTRY_TEST_SRC))))

# Expert-FFN kernel test: compile the test + the kernel core together in one nvcc
# invocation (-rdc device-link is automatic for a single-call executable build).
$(EXPERT_FFN_TEST_TARGET): tests/expert_ffn_test.cu $(SRC_DIR)/kernels/expert_ffn.cu $(SRC_DIR)/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# DataBlock substrate gate: test only (headers are self-contained; no daemon objects).
$(DATABLOCK_TEST_TARGET): tests/datablock_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

# Pipeline gate (Step 2). Gate A is host-only (validator/builder/unroll/ABI). Gate B runs the
# real daemons via HostScheduler and reads the per-issue-round trace ring, so the target builds
# all lib sources single-shot with -DTAPID_TEST_PIPELINE_TRACE (coord-e2e pattern: flagged
# objects never land in build/, production targets unaffected). Gate B is runtime-gated on GPUs.
PIPELINE_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/main.cu $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(KERNEL_SRCS)
$(eval $(call LINK_SET,trace,$(PIPELINE_TEST_TARGET),\
    $(call setobj,trace,$(PIPELINE_LIB_CU_SRCS) $(CPP_SRCS) tests/pipeline_test.cu)))

SOP_TEST_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/main.cu $(SRC_DIR)/tapid_main.cu $(SRC_DIR)/sops_builtin.cu,$(CU_SRCS)) $(KERNEL_SRCS)
$(eval $(call LINK_SET,trace,$(SOP_TEST_TARGET),\
    $(call setobj,trace,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/sop_test.cu tests/sop_test_sops.cu)))

# Registered-SOP acceptance runner. Same lib/flag set as sop_test (no builtins, so
# the registrar path is the only source of SOPs) plus the Step-3 gate SOPs — which
# is what lets a case row reuse an existing gate — plus every developer SOP TU.
$(eval $(call LINK_SET,sopdev,$(SOP_GATE_TEST_TARGET),\
    $(call setobj,sopdev,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/sop_gate_test.cu tests/sop_test_sops.cu $(QWEN27B_SOP_SRCS) $(QWEN27B_KERNEL_SRCS))))

$(eval $(call LINK_SET,gemmexp,$(GEMM_CHAIN_BENCH_TARGET),\
    $(call setobj,gemmexp,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) $(GEMM_CHAIN_SRCS))))
$(eval $(call LINK_SET,gemmexp_profile,$(GEMM_CHAIN_PROFILE_TARGET),\
    $(call setobj,gemmexp_profile,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) $(GEMM_CHAIN_SRCS))))

$(eval $(call LINK_SET,gemvexp,$(GEMV_CHAIN_BENCH_TARGET),\
    $(call setobj,gemvexp,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) $(GEMV_CHAIN_SRCS))))
$(eval $(call LINK_SET,gemvexp_profile,$(GEMV_CHAIN_PROFILE_TARGET),\
    $(call setobj,gemvexp_profile,$(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) $(GEMV_CHAIN_SRCS))))

# Python pipeline scaffold (./scripts/pdev.sh). Shared library over the flat C ABI
# in src/tapid/pyshim.cu; python drives it with ctypes and owns the weights.
#
# TU set = sop_gate_test's, with the entrypoint TU swapped:
#   tests/sop_gate_test.cu is OUT (it owns main() and a C++ case table), and
#   src/tapid/pyshim.cu is IN — the boundary itself. pyshim.cu lives under
#   src/tapid/, which CU_SRCS does not wildcard, so it cannot leak into any
#   other target.
#
# That is the WHOLE difference. Since the sopdev rule above grew
# $(QWEN27B_KERNEL_SRCS), sop_gate_test and libtapid_py.so link an otherwise
# identical set — same daemons, same -D flags, same developer SOP and WorkerOP
# TUs — and differ only by that one file plus the -fPIC in SETFLAGS_pyshim.
# Keep it that way: the equivalence is what makes "pdev.sh <case> agrees with
# sdev.sh <case>" a real check rather than two runners that both emit numbers.
#
# (Both targets link tests/qwen27b_ops/*.cu because a SOP's stages routinely name
# bodies that live there — the GDN SOP's stage 0 is qwen27b::op::RmsNorm from
# tests/qwen27b_ops/rmsnorm_workerop.cu. Before that landed, such a SOP resolved
# its stages to nothing under sdev.sh. See scripts/README.md §2 for the full
# source-to-binary matrix.)
PYSHIM_SRCS   := $(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/sop_test_sops.cu \
                 $(QWEN27B_SOP_SRCS) $(QWEN27B_KERNEL_SRCS) $(SRC_DIR)/tapid/pyshim.cu
$(eval $(call LINK_SHARED,pyshim,$(PYSHIM_TARGET),$(call setobj,pyshim,$(PYSHIM_SRCS))))
$(eval $(call LINK_SHARED,profilepy,$(PROFILE_PYSHIM_TARGET),$(call setobj,profilepy,$(PYSHIM_SRCS))))

# Issue #122 per-SOP profile runner: sop_gate_test rebuilt with the
# sopgate_profile flag set (TAPID_TEST_CORE_PROFILE on, no -fPIC, no
# TOKEN_BUFFERS override) so --profile-bin can dump a raw CoreProfile blob per
# SOP. Source set is identical to sop_gate_test (sopdev), only the SETFLAGS
# change.
SOP_GATE_PROFILE_SRCS := $(SOP_TEST_LIB_CU_SRCS) $(CPP_SRCS) tests/sop_gate_test.cu tests/sop_test_sops.cu $(QWEN27B_SOP_SRCS) $(QWEN27B_KERNEL_SRCS)
$(eval $(call LINK_SET,sopgate_profile,$(SOP_GATE_PROFILE_TEST_TARGET),$(call setobj,sopgate_profile,$(SOP_GATE_PROFILE_SRCS))))

$(CORE_PROFILE_TEST_TARGET): tests/core_profile_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -DTAPID_TEST_CORE_PROFILE $< -o $@

$(GRAPH_BUILDER_TEST_TARGET): tests/graph_builder_test.cu $(SRC_DIR)/registries.cu \
		$(SRC_DIR)/kernels/expert_ffn.cu tests/qwen27b_ops/rmsnorm_workerop.cu \
		tests/qwen27b_ops/down_accum_workerop.cu tests/qwen27b_sops/mlp_sop.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Same standalone shape as graph-builder-test plus the graph runtime TU: the
# whole point of the S1 ABI is that InitBatch needs no daemon to run.
$(GRAPH_RUNTIME_TEST_TARGET): tests/graph_runtime_test.cu \
		$(SRC_DIR)/graph_orchestration.cu $(SRC_DIR)/registries.cu \
		$(SRC_DIR)/kernels/expert_ffn.cu tests/qwen27b_ops/rmsnorm_workerop.cu \
		tests/qwen27b_ops/down_accum_workerop.cu tests/qwen27b_sops/mlp_sop.cu \
		$(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(WORKEROP_TEST_TARGET): tests/workerop_test.cu $(SRC_DIR)/registries.cu $(SRC_DIR)/kernels/expert_ffn.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(RUNTIME_SHAPE_TEST_TARGET): tests/runtime_shape_test.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/runtime_shape_test.cu -o $@

# Step 4.5 Tier 1: sop-test pattern (no production builtins — the SDK-pure developer TU
# supplies all SOPs/WorkerOPs) + N_WORK_SLABS=9 so >= 2 batches can hold reservations.
WHEEL_E2E_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/main.cu $(SRC_DIR)/tapid_main.cu $(SRC_DIR)/sops_builtin.cu,$(CU_SRCS)) $(KERNEL_SRCS)
$(eval $(call LINK_SET,wheel,$(WHEEL_E2E_TARGET),\
    $(call setobj,wheel,$(WHEEL_E2E_LIB_CU_SRCS) $(CPP_SRCS) tests/wheel_e2e_test.cu tests/wheel_e2e_sops.cu)))

# Step 4.5 Tiers 2/3: full runtime + the SDK-pure movement vocabulary (same pattern as
# wheel-e2e-test). Trace flag for the boundary-lineage asserts; slab knob for concurrency.
$(eval $(call LINK_SET,wheel,$(MOVEMENT_E2E_TARGET),\
    $(call setobj,wheel,$(WHEEL_E2E_LIB_CU_SRCS) $(CPP_SRCS) tests/movement_e2e_test.cu tests/wheel_e2e_sops.cu)))

# Phase 5a Step 6 — layer-shape template SDK drop-in (host-only registry; no
# daemon objects, no GPU launch). Single-shot with the g_layer_shapes[] table
# owner in src/tapid/. The drop-in TU includes only tapid/layer_shape.cuh.
$(SDK_DROPIN_LAYER_SHAPE_TEST_TARGET): tests/sdk_dropin_layer_shape_test.cu src/tapid/tapid_layer_shape.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5a Step 6 — WorkerOP/SOP/coord drop-in registration smokes. Single-shot
# with src/registries.cu (Registrar ctor + RegistryList + HostSopFor). No GPU
# launch; the drop-in TU includes only the matching tapid/*.cuh public header.
$(SDK_DROPIN_WORKEROP_TEST_TARGET): tests/sdk_dropin_workerop_test.cu src/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(SDK_DROPIN_SOP_TEST_TARGET): tests/sdk_dropin_sop_test.cu src/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

$(SDK_DROPIN_COORD_TEST_TARGET): tests/sdk_dropin_coord_test.cu src/registries.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5a Step 6 — runtime facade smoke (full lib + the new facade/table TUs
# under src/tapid/; excludes main.cu/tapid_main.cu). GPU test: load_model,
# coord control, dump_config, feed/gather. No public set_program call (D6.7).
RUNTIME_API_LIB_CU_SRCS := $(filter-out $(SRC_DIR)/main.cu $(SRC_DIR)/tapid_main.cu,$(CU_SRCS)) $(KERNEL_SRCS) $(SRC_DIR)/tapid/tapid_runtime.cu $(SRC_DIR)/tapid/tapid_layer_shape.cu
# Flagless: reuse the production objects in build/ rather than a private copy.
NONE_LIB_OBJS := $(LIB_CU_OBJS) $(CPP_OBJS) $(BUILD_DIR)/tapid_runtime.o $(BUILD_DIR)/tapid_layer_shape.o
$(eval $(call LINK_SET,none,$(RUNTIME_API_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(BUILD_DIR)/runtime_api_test.o))

$(eval $(call LINK_SET,none,$(DENSEWEIGHT_GPU_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(BUILD_DIR)/denseweight_gpu_test.o))

# Phase 5a Step 6.5 — thorough SDK + runtime procedure (DESIGN_step6p5). Single-shot
# with the full lib (excludes main.cu/tapid_main.cu) + the tapid facade/table TUs
# + the SDK-only developer directory (workerops/sops/coord/layer_shape). Built with
# the trace flag (harness-only boundary/coord diagnostics), the work-slab knob
# (>= 2 concurrent batch reservations), and the test-coord flag (DirectWriteIntent
# cookie/counter witness + the test injection path that fires the developer
# protocols). GPU test: load_model, feed/gather with CPU oracle, coordination
# control + injection, perf guard.
$(eval $(call LINK_SET,full,$(STEP6P5_TEST_TARGET),\
    $(call setobj,full,$(RUNTIME_API_LIB_CU_SRCS) $(CPP_SRCS) $(STEP6P5_KERNEL_SRCS) tests/phase5a_step6p5_full_procedure_test.cu)))

$(PHASE5B_STEP1_MODEL_FORMAT_TEST_TARGET): tests/phase5b_step1_model_format_test.cu src/tapid/model_format_hf_qwen.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_INPUTS) -o $@

# Phase 5b — Qwen3.6-27B golden-driven kernel gate. Single-shot compile of the
# developer kernel TUs plus the runner. This is the binary interns iterate on;
# see doc/.../HOWTO_run_kernels.md.
$(eval $(call LINK_SET,none,$(QWEN27B_KERNEL_TEST_TARGET),\
    $(NONE_LIB_OBJS) $(patsubst %,$(BUILD_DIR)/%.o,$(basename $(notdir $(QWEN27B_KERNEL_SRCS)))) \
    $(BUILD_DIR)/qwen27b_kernel_test.o))

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(LIB_CU_OBJS) $(BUILD_DIR)/main.o $(CPP_OBJS) $(DLINK_OBJ)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(NVCC_INPUTS)

# compile CUDA files from src/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA files from src/kernels/
$(BUILD_DIR)/%.o: $(SRC_DIR)/kernels/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile CUDA integration runners from tests/
$(BUILD_DIR)/%.o: tests/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile the tapid facade/table TUs into the flagless set
$(BUILD_DIR)/%.o: $(SRC_DIR)/tapid/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile the Qwen kernel-developer TUs into the flagless set
$(BUILD_DIR)/%.o: tests/qwen27b_ops/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -c $< -o $@

# compile C++ files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(DEPFLAGS) -x c++ -c $< -o $@

# device link step (required with -rdc=true across multiple .cu files)
# Only the default-app entrypoint (main.o); excludes tapid_main.o.
$(DLINK_OBJ): $(LIB_CU_OBJS) $(BUILD_DIR)/main.o $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $(NVCC_INPUTS) -o $@

# tapid service daemon — links the tapid_main entrypoint, not main.o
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
	$(NVCC) $(NVCC_FLAGS) tests/phase3_contracts.cu -o $(BUILD_DIR)/phase3_contracts
	$(BUILD_DIR)/phase3_contracts

test-device-agent-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/phase3_device_agent_contracts.cu -o $(BUILD_DIR)/phase3_device_agent_contracts
	$(BUILD_DIR)/phase3_device_agent_contracts

test-decoder-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/phase3_decoder_contracts.cu -o $(BUILD_DIR)/phase3_decoder_contracts
	$(BUILD_DIR)/phase3_decoder_contracts

test-host-command-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/phase3_host_command_contracts.cu -o $(BUILD_DIR)/phase3_host_command_contracts
	$(BUILD_DIR)/phase3_host_command_contracts

test-daemon-layout:
	@if grep -nE 'N_WORKERS_PER_DEVICE[[:space:]]*[+][[:space:]]*7|role[[:space:]]*-[[:space:]]*7|N[+]6|blockIdx.x[[:space:]]*-[[:space:]]*7' src/device_agent.cu include/device_agent.cuh include/workers.cuh README.md; then \
		echo "hardcoded daemon block count remains"; exit 1; \
	fi

test-jobissuer-pipeline-source:
	@grep -q 'ReadPipelineSnapshot' src/scheduler_daemons.cu
	@grep -q 'pipeline_snapshot.stages' src/scheduler_daemons.cu

test-command-exercise-source: test-phase3-e2e-source

test-phase3-e2e-source:
	@grep -q 'phase3-e2e' tests/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_EXERCISE_COMMANDS' tests/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_UPDATE_TWOSTAGE' tests/phase3_e2e_runner.cu
	@grep -q 'set_pipeline' tests/phase3_e2e_runner.cu
	@grep -q 'update_directive' tests/phase3_e2e_runner.cu
	@grep -q 'TAPID_PHASE3_SWITCH_DRAIN' tests/phase3_e2e_runner.cu
	@grep -q 'pipeline-switch-drain' tests/phase3_e2e_runner.cu
	@if grep -q 'TAPID_PHASE3_' src/main.cu; then \
		echo "Phase 3 E2E probes must not live in src/main.cu"; exit 1; \
	fi

test-phase3c-source-contracts:
	bash tests/phase3c_source_contracts.sh

test-phase5a-step2-source-contracts:
	bash tests/phase5a_step2_source_contracts.sh

test-phase5a-step3-source-contracts:
	bash tests/phase5a_step3_source_contracts.sh

test-phase5a-step4-source-contracts:
	bash tests/phase5a_step4_source_contracts.sh

test-phase4-contracts: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) tests/phase4_contracts.cu -o $(BUILD_DIR)/phase4_contracts
	$(BUILD_DIR)/phase4_contracts

test-phase4b-shutdown-contracts:
	bash tests/phase4b_shutdown_contracts.sh

test-phase4-e2e-source:
	@grep -q 'phase4-e2e' tests/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_DEFAULTS' tests/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_ROUND_TRIP' tests/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_ZERO_REJECT' tests/phase4_e2e_runner.cu
	@grep -q 'TAPID_PHASE4_HOTSPOT_THRESHOLD' tests/phase4_e2e_runner.cu
	@grep -q 'update_config' tests/phase4_e2e_runner.cu
