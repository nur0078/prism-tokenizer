CXX      := g++
NVCC     := /usr/local/cuda/bin/nvcc
CUDA_INC := /usr/local/cuda/include
CUDA_LIB := /usr/local/cuda/lib64

CXXFLAGS := -std=c++23 -O3 -march=native -mtune=native -fPIC -Wall -Wextra -pthread -Iinclude -Isrc -I$(CUDA_INC)
NVFLAGS  := -std=c++20 -O3 -arch=native -Xcompiler "-fPIC -O3 -march=native -Wall" -Iinclude -Isrc

BUILD_DIR := build
LIB_OUT   := lib/libprism.so
CLI_OUT   := bin/prism
EVAL_OUT  := bin/sota_eval

CPP_OBJS := $(BUILD_DIR)/encoder.o $(BUILD_DIR)/trainer.o $(BUILD_DIR)/c_api.o
CU_OBJS  := $(BUILD_DIR)/gpu_prism.o

.PHONY: all clean test bench

all: $(LIB_OUT) $(CLI_OUT) $(EVAL_OUT)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) lib bin

$(BUILD_DIR)/encoder.o: src/encoder.cpp include/prism.hpp include/prism_c.h src/trie.hpp src/numeric.hpp src/chunker.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/trainer.o: src/trainer.cpp include/prism.hpp include/prism_c.h src/trie.hpp src/numeric.hpp src/chunker.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/c_api.o: src/c_api.cpp include/prism.hpp include/prism_c.h include/prism_gpu.hpp src/chunker.hpp src/numeric.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/gpu_prism.o: src/gpu_prism.cu include/prism_gpu.hpp include/prism.hpp src/trie.hpp src/numeric.hpp src/chunker.hpp | $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) -c $< -o $@

$(LIB_OUT): $(CPP_OBJS) $(CU_OBJS)
	$(CXX) -shared -O3 -pthread $^ -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -o $@

$(CLI_OUT): src/cli.cpp $(LIB_OUT)
	$(CXX) $(CXXFLAGS) $< -Llib -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,$(CUDA_LIB) -lprism -L$(CUDA_LIB) -lcudart -o $@

$(EVAL_OUT): benchmarks/sota_eval.cpp $(LIB_OUT)
	$(CXX) $(CXXFLAGS) $< -Llib -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,$(CUDA_LIB) -lprism -L$(CUDA_LIB) -lcudart -o $@

test: all
	python3 tests/test_prism.py

bench: all
	python3 benchmarks/run_benchmarks.py

clean:
	rm -rf $(BUILD_DIR) lib bin
