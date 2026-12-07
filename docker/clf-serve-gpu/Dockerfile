# The Prosell sell-check classifier service's GPU runtime: python 3.12 and the classifier GPU Job's own pinned
# environment (torch 2.9.1+cu128 and its nvidia-* wheels), unchanged.
#
# Dependencies only, as docker/clf-serve (the CPU image): the model and the code that runs it come from the classifier's
# bucket, each object checked against its sha256 pin in ai-nd-co/k3s-gpu-cluster (terraform/89-prosell-classifier-serve.tf),
# and the container runs python3 /srv/code/serve_http.py with DEVICE=cuda.
#
# requirements.txt is a byte copy of k3s-gpu-cluster terraform/prosell-classifier-train/requirements.txt (the GPU Job's
# environment, proven on the 5070 Ti; cu128 covers the RTX 3060's sm_86, and every node runs driver 595.99.02 / CUDA
# 13.2). Installed with --no-deps --require-hashes from the cu128 index plus PyPI, as that Job's run.sh does: nothing
# unpinned enters. The CUDA driver comes from the node (runtimeClassName nvidia); nothing CUDA is in the base image.
# The container runs as uid 1000 and needs no network at start.

FROM python:3.12-slim

LABEL org.opencontainers.image.source=https://github.com/ai-nd-co/agent-tools \
      org.opencontainers.image.description="Prosell sell-check classifier service runtime (CUDA 12.8, dependencies only)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN useradd --create-home --uid 1000 app

COPY docker/clf-serve-gpu/requirements.txt /opt/clf-serve/requirements.txt
RUN pip install --no-deps --require-hashes --index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple -r /opt/clf-serve/requirements.txt \
    && python -c "import torch, torchvision, transformers, safetensors, accelerate, PIL, numpy; assert torch.__version__ == '2.9.1+cu128', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda"

USER app
WORKDIR /home/app
CMD ["python3", "-c", "print('mount the code at /srv/code and run DEVICE=cuda python3 /srv/code/serve_http.py')"]
