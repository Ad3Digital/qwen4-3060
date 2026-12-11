NVCC := /opt/cuda/bin/nvcc
CXXFLAGS := -O3 -std=c++17
NVCCFLAGS := -O3 -std=c++17 -arch=sm_86 --use_fast_math -Xcompiler "-O3 -Wall"

all: qwen4-3060

qwen4-3060: engine.cu main.cpp engine.hpp gguf.hpp json.hpp kernels.cuh prefill.cuh quant_tables.cuh
	$(NVCC) $(NVCCFLAGS) engine.cu main.cpp -o qwen4-3060 -lcublas -lpthread

clean:
	rm -f qwen4-3060
