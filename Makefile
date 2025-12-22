# Compiler
NVCC := nvcc

# Directories
SRC_DIR := src
INC_DIR := include

# Compiler flags (tell it where to find headers)
NVCC_FLAGS := -I$(INC_DIR) -O2 -rdc=true

# Find all .cu files in src/
SRCS := $(wildcard $(SRC_DIR)/*.cu)

# Convert .cu filenames to .o filenames (e.g., src/main.cu -> src/main.o)
OBJS := $(SRCS:.cu=.o)

# Main target
app: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) -o $@ $^

# --- THE MISSING PART ---
# This rule tells make how to build src/%.o from src/%.cu
$(SRC_DIR)/%.o: $(SRC_DIR)/%.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@
# ------------------------

clean:
	rm -f $(SRC_DIR)/*.o app