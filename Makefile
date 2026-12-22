# CUDA GEMM Optimization - Makefile

# Compiler
NVCC = nvcc

# Compilation flags
NVCCFLAGS = -O3 -std=c++11

# Architecture (change based on your GPU)
# Common values:
#   sm_70: V100
#   sm_75: RTX 2080, Titan RTX
#   sm_80: A100
#   sm_86: RTX 3090, RTX 3080
#   sm_89: RTX 4090
ARCH = sm_86

# Directories
SRC_DIR = src
BUILD_DIR = build

# Source files
SOURCES = $(wildcard $(SRC_DIR)/*.cu)

# Executables (one per .cu file)
EXECUTABLES = $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%,$(SOURCES))

# Default target
all: $(BUILD_DIR) $(EXECUTABLES)

# Create build directory
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Compile each .cu file to executable
$(BUILD_DIR)/02_gemm_comparison: LDLIBS = -lcublas

$(BUILD_DIR)/%: $(SRC_DIR)/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) $< -o $@ $(LDLIBS)
	@echo "Built: $@"

# Clean
clean:
	rm -rf $(BUILD_DIR)

# Run naive GEMM
run_naive: $(BUILD_DIR)/01_naive_gemm
	@echo "Running Naive GEMM (1024x1024x1024)..."
	./$(BUILD_DIR)/01_naive_gemm 1024 1024 1024

# Help
help:
	@echo "CUDA GEMM Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all         - Build all kernels (default)"
	@echo "  clean       - Remove build directory"
	@echo "  run_naive   - Run naive GEMM with default size"
	@echo "  help        - Show this message"
	@echo ""
	@echo "Variables:"
	@echo "  ARCH        - GPU architecture (default: sm_86)"
	@echo "                Set with: make ARCH=sm_86"

.PHONY: all clean run_naive help

# Apple GPU (Metal) comparison. Needs macOS with the Xcode command line tools, not CUDA.
METAL_FLAGS = -O3 -std=c++17 -fobjc-arc -Wall -Wextra
METAL_LIBS = -framework Foundation -framework Metal -framework MetalPerformanceShaders

$(BUILD_DIR)/03_metal_gemm: $(SRC_DIR)/03_metal_gemm.mm | $(BUILD_DIR)
	clang++ $(METAL_FLAGS) $< -o $@ $(METAL_LIBS)
	@echo "Built: $@"

metal: $(BUILD_DIR)/03_metal_gemm

.PHONY: metal
