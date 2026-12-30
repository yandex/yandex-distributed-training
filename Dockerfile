FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates build-essential libopenmpi-dev openmpi-bin libibverbs-dev librdmacm-dev libnuma-dev pkg-config \
        cmake git libfmt-dev ninja-build python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.12.24 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:${PATH} \
    UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_CONCURRENT_BUILDS=4 \
    CUDA_HOME=/usr/local/cuda MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi \
    LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    TORCH_CUDA_ARCH_LIST="9.0;10.0" FLASH_ATTN_CUDA_ARCHS="80;90;100" \
    MAX_JOBS=10 NVCC_THREADS=2

RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv --python /usr/bin/python3 \
    && uv pip install --python /opt/venv --torch-backend cu130 \
        torch==2.13.0 setuptools==80.10.2 wheel==0.48.0 packaging==26.4 \
        ninja==1.13.2 pybind11==3.1.0 nvidia-mathdx==25.6.0 mpi4py==4.1.1

# Use the cuDNN and NCCL versions installed with PyTorch.
ENV NVIDIA_LIBS=/opt/venv/lib/python3.12/site-packages/nvidia
ENV CUDNN_PATH=${NVIDIA_LIBS}/cudnn \
    CPATH=/usr/local/cuda/include/cccl:${NVIDIA_LIBS}/cudnn/include:${NVIDIA_LIBS}/nccl/include \
    LD_LIBRARY_PATH=${NVIDIA_LIBS}/cudnn/lib:${NVIDIA_LIBS}/nccl/lib:${LD_LIBRARY_PATH}

WORKDIR /opt/ydt
COPY pyproject.toml uv.lock ./
COPY core/pyproject.toml core/
COPY fake-fsdp/pyproject.toml fake-fsdp/
COPY rl/pyproject.toml rl/
COPY yccl/pyproject.toml yccl/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --all-packages --all-extras --no-default-groups --inexact --no-install-workspace --refresh-package deep-ep

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --all-packages --all-extras --no-default-groups --inexact --refresh-package yccl
CMD ["bash"]
