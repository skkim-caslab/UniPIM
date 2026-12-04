# UniPIM artifact evaluation image (HPCA 2027).
#
# Contents: the tool versions behind the released results.
#   - Yosys 0.53+101 (git 0b19f628e)      DensePIM / CSR / COO / UniPIM 32 B array reports
#   - Yosys 0.9 (Ubuntu 22.04 package)     16 B array and UniPIM control-module reports
#   - OpenSTA 2.7.0  (git ffabd65e39f0)   static timing / power of the synthesized netlists
#   - Python 3.10 with CPU PyTorch, ScaleSim 2.0.2, NumPy, pandas, Matplotlib
#
# Build from the repository root:
#   docker build -t hpca2027_unipim_ae -f ae/Dockerfile ae
# The repository itself is bind-mounted at run time (see ae/README.md).

############################ stage 1: EDA tools ############################
FROM ubuntu:22.04 AS eda

ARG YOSYS_COMMIT=0b19f628e
ARG OPENSTA_COMMIT=ffabd65e39f036b9eb511d3b9d9887772d56e72b
ARG CUDD_VERSION=3.0.0
ARG JOBS=8

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git wget build-essential cmake pkg-config \
        autoconf automake libtool \
        bison flex libfl-dev gawk swig tcl-dev libreadline-dev libffi-dev zlib1g-dev \
        libeigen3-dev libboost-system-dev libboost-python-dev python3 \
    && rm -rf /var/lib/apt/lists/*

# CUDD (BDD package required by OpenSTA)
RUN wget -q https://github.com/The-OpenROAD-Project/cudd/archive/refs/tags/${CUDD_VERSION}.tar.gz -O /tmp/cudd.tgz \
    && mkdir -p /tmp/cudd && tar xzf /tmp/cudd.tgz -C /tmp/cudd --strip-components=1 \
    && cd /tmp/cudd && (autoreconf -fi >/dev/null 2>&1 || true) \
    && ./configure --prefix=/opt/cudd >/dev/null && make -j${JOBS} >/dev/null && make install >/dev/null \
    && rm -rf /tmp/cudd /tmp/cudd.tgz

# OpenSTA 2.7.0
RUN git clone https://github.com/The-OpenROAD-Project/OpenSTA.git /tmp/OpenSTA \
    && cd /tmp/OpenSTA && git checkout -q ${OPENSTA_COMMIT} \
    && mkdir build && cd build \
    && cmake -DCUDD_DIR=/opt/cudd -DCMAKE_BUILD_TYPE=Release .. >/dev/null \
    && make -j${JOBS} sta >/dev/null \
    && install -m 755 sta /usr/local/bin/sta \
    && rm -rf /tmp/OpenSTA

# Yosys 0.53+101
RUN git clone https://github.com/YosysHQ/yosys.git /tmp/yosys \
    && cd /tmp/yosys && git checkout -q ${YOSYS_COMMIT} \
    && git submodule update --init --recursive \
    && make config-gcc >/dev/null \
    && make -j${JOBS} ENABLE_TCL=1 ENABLE_READLINE=1 >/dev/null \
    && make install PREFIX=/usr/local >/dev/null \
    && rm -rf /tmp/yosys

############################ stage 2: runtime ############################
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git rsync bc make vim less \
        libtcl8.6 tcl libreadline8 libffi8 zlib1g libgomp1 \
        python3 python3-pip python-is-python3 fonts-dejavu-core \
        yosys \
    && rm -rf /var/lib/apt/lists/*

COPY --from=eda /usr/local/bin/ /usr/local/bin/
COPY --from=eda /usr/local/share/yosys/ /usr/local/share/yosys/

# Simulator and figure scripts (CPU only)
RUN pip3 install --no-cache-dir \
        numpy==1.26.4 pandas==2.2.3 matplotlib==3.9.4 scalesim==2.0.2 \
    && pip3 install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

ENV UNIPIM_HOME=/workspace/UniPIM \
    YOSYS=/usr/local/bin/yosys \
    YOSYS09=/usr/bin/yosys \
    STA=/usr/local/bin/sta \
    MPLBACKEND=Agg
WORKDIR /workspace/UniPIM

CMD ["/bin/bash"]
