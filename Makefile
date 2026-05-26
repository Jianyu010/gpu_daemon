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

CU_SRCS      := $(wildcard $(SRC_DIR)/*.cu)
KERNEL_SRCS  := $(wildcard $(SRC_DIR)/kernels/*.cu)
CPP_SRCS     := $(wildcard $(SRC_DIR)/*.cpp)
CU_OBJS      := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS))
KERNEL_OBJS  := $(patsubst $(SRC_DIR)/kernels/%.cu,$(BUILD_DIR)/%.o,$(KERNEL_SRCS))
CPP_OBJS     := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
ALL_CU_OBJS  := $(CU_OBJS) $(KERNEL_OBJS)

DLINK_OBJ := $(BUILD_DIR)/dlink.o
TARGET    := $(BUILD_DIR)/tapid_test

.PHONY: all clean test-contracts test-device-agent-contracts test-decoder-contracts test-host-command-contracts test-daemon-layout test-jobissuer-pipeline-source test-command-exercise-source test-phase3c-source-contracts

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TARGET): $(ALL_CU_OBJS) $(CPP_OBJS) $(DLINK_OBJ)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

# compile CUDA files from src/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# compile CUDA files from src/kernels/
$(BUILD_DIR)/%.o: $(SRC_DIR)/kernels/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

# compile C++ files
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -x c++ -c $< -o $@

# device link step (required with -rdc=true across multiple .cu files)
$(DLINK_OBJ): $(ALL_CU_OBJS) | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -dlink $^ -o $@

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
	@if grep -nE 'N_WORKERS_PER_DEVICE[[:space:]]*[+][[:space:]]*6|role[[:space:]]*-[[:space:]]*6|N[+]5|blockIdx.x[[:space:]]*-[[:space:]]*6' src/device_agent.cu include/device_agent.cuh include/workers.cuh README.md; then \
		echo "hardcoded daemon block count remains"; exit 1; \
	fi

test-jobissuer-pipeline-source:
	@grep -q 'ReadPipelineSnapshot' src/scheduler_daemons.cu
	@grep -q 'pipeline_snapshot.stages' src/scheduler_daemons.cu

test-command-exercise-source:
	@grep -q 'TAPID_PHASE3_EXERCISE_COMMANDS' src/main.cu
	@grep -q 'set_pipeline' src/main.cu
	@grep -q 'update_directive' src/main.cu

test-phase3c-source-contracts:
	bash tests/phase3c_source_contracts.sh
