# The Prosell sell-check classifier service's runtime: python 3.12 and the classifier's own pinned environment, on CPU.
#
# Dependencies only. The model (WeMM-Ecom-2B + prosell-classifier's LoRA and heads) and the code that runs it
# (serve_ref.py with the training code it reuses, and the HTTP wrapper serve_http.py) are NOT in this image: the pod's
# init container fetches them from the classifier's bucket, each object checked against its sha256 pin in
# ai-nd-co/k3s-gpu-cluster (terraform/89-prosell-classifier-serve.tf), and the container runs
#   python3 /srv/code/serve_http.py
# with /srv/code on PYTHONPATH. So this image changes only when the environment does.
#
# requirements.txt is the GPU Job's environment with torch/torchvision as their +cpu builds and no CUDA wheels, installed
# with --no-deps --require-hashes: nothing unpinned enters. The container runs as uid 1000 and needs no network at
# start (the files are already on the pod's volume).

FROM python:3.12-slim

# Links the GHCR package to this repository, so the workflow's GITHUB_TOKEN may create and push it.
LABEL org.opencontainers.image.source=https://github.com/ai-nd-co/agent-tools \
      org.opencontainers.image.description="Prosell sell-check classifier service runtime (CPU, dependencies only)"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN useradd --create-home --uid 1000 app

COPY docker/clf-serve/requirements.txt /opt/clf-serve/requirements.txt
RUN pip install --no-deps --require-hashes -r /opt/clf-serve/requirements.txt \
    && python -c "import torch, torchvision, transformers, safetensors, accelerate, PIL, numpy; assert torch.__version__.endswith('+cpu'), torch.__version__"

USER app
WORKDIR /home/app
CMD ["python3", "-c", "print('mount the code at /srv/code and run python3 /srv/code/serve_http.py')"]
