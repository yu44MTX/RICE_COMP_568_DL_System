NVCC ?= nvcc
ARCH ?= -arch=sm_80
# Override CXXFLAGS to avoid conda/environment gcc flags
CXXFLAGS := -O3 -std=c++17
INCLUDES := -I./src

# Derive CUDA library paths from nvcc (NVIDIA HPC SDK layout)
CUDA_BIN := $(shell which $(NVCC))
CUDA_HOME := $(shell dirname $(shell dirname $(CUDA_BIN)))
CUDA_LIB := $(CUDA_HOME)/lib64
SDK_CUDA_DIR := $(shell dirname $(CUDA_HOME))
SDK_BASE := $(shell dirname $(SDK_CUDA_DIR))
MATH_LIB := $(SDK_BASE)/math_libs/lib64

# Link against cuBLAS from system CUDA
LIBS := -L$(CUDA_LIB) -L$(MATH_LIB) -lcublas

SRC := $(wildcard src/*.cu)
BIN_DIR := bin
TARGET := $(BIN_DIR)/dmlp

all: $(TARGET)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(TARGET): $(SRC) | $(BIN_DIR)
	$(NVCC) $(ARCH) $(CXXFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

clean:
	rm -rf $(BIN_DIR)

.PHONY: all clean

