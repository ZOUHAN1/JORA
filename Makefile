NVCC ?= nvcc
ARCH ?= 90
HOST_FLAGS ?=
PYTHON ?= python3

.PHONY: all test
all: jora/libjora.so

jora/libjora.so: jora/csrc/row4.cu jora/csrc/fastdiv.cu Makefile
	$(NVCC) $(HOST_FLAGS) -shared -O3 -Xcompiler -fPIC --fmad=false -std=c++11 \
	  -gencode=arch=compute_$(ARCH),code=sm_$(ARCH) $< -o $@

test:
	$(PYTHON) -m unittest discover -v -s tests
