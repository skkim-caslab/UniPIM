# Environment for the simulator, the figure scripts and the synthesis scripts.
# GPU pruning runs use their own CUDA environment.
#
# Synthesis tools (not bundled; scripts use yosys / sta from PATH or YOSYS= / STA=):
#   - Yosys 0.9 comes from apt below (block-size flow, and the 16 B array and
#     UniPIM control-module reports of run_all.sh via YOSYS09).
#   - The released DensePIM / CSR / COO / 32 B array reports used Yosys 0.53, which
#     apt does not ship; build it from source if Table III must match exactly:
#       git clone -b yosys-0.53 https://github.com/YosysHQ/yosys && cd yosys && make -j && make install
#   - OpenSTA is not packaged for Ubuntu 22.04; build it from source
#     (https://github.com/The-OpenROAD-Project/OpenSTA, see its README for the
#     CMake build and dependencies) and put `sta` on PATH. The block-size flow used
#     OpenSTA 2.0.17; the int8 reports are reproduced with OpenSTA 2.7.0.
#   - ae/Dockerfile builds all of these; use it for artifact evaluation.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    build-essential cmake git wget vim bc \
    tcl-dev swig bison flex libeigen3-dev zlib1g-dev \
    iverilog \
    yosys \
    python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Figure scripts and the simulator (CPU PyTorch)
RUN pip3 install matplotlib numpy pandas scalesim==2.0.2 && \
    pip3 install torch --index-url https://download.pytorch.org/whl/cpu

ENV UNIPIM_HOME=/workspace/UniPIM
WORKDIR /workspace/UniPIM

CMD ["/bin/bash"]
