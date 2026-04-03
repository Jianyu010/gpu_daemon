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

.PHONY: all clean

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
