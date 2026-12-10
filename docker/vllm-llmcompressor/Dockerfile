# vLLM 0.35.0 plus llm-compressor 0.15.0: the image for Prosell's serving-speed screening (k3s-gpu-cluster, a Job on
# office-pc's GPU0). It quantizes the merged run 37 e3 MiLMMT-46-4B to W4A16 (GPTQ / AWQ, compressed-tensors format) and
# serves the result with vLLM, so the 4-bit engine arms need no pip at run time (office-k3s's rule: installs live in
# images, pinned).
#
# Base: the official vllm/vllm-openai v0.35.0 image (CPython 3.14) by its multi-arch index digest (Docker Hub, 12-10).
# Added: exactly the packages in requirements.lock, by version and sha256, with no dependency resolution (--no-deps
# --require-hashes --only-binary). The base exports UV_OVERRIDE (an unhashed NCCL pin) for its own installs: unset for
# this one, as vLLM's Dockerfile does for its hashed installs. The base already reports some inherited `uv pip check`
# conflicts (e.g. torch's NCCL pin against the bundled NCCL, LMCache's OpenTelemetry caps), so the build compares the
# check before and after and fails only on a NEW one. The imports below must work. No model is baked in.
#
# Run (as the cluster does):
#   quantize: docker run --gpus all --entrypoint python3 <image> /job/quantize.py ...
#   serve:    docker run --gpus all <image> /models/<dir> --port 8000 ...     (the entrypoint is `vllm serve`)
FROM vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

COPY docker/vllm-llmcompressor/requirements.lock /tmp/requirements.lock

RUN set -eu; \
    (uv pip check --system 2>&1 || true) | sort > /tmp/check-before.txt; \
    env -u UV_OVERRIDE uv pip install --system --no-deps --require-hashes --only-binary :all: -r /tmp/requirements.lock; \
    (uv pip check --system 2>&1 || true) | sort > /tmp/check-after.txt; \
    new=$(comm -13 /tmp/check-before.txt /tmp/check-after.txt | grep -vE '^(Checked|All installed packages are compatible)' || true); \
    if [ -n "$new" ]; then echo "new dependency conflicts after the llm-compressor install:"; echo "$new"; exit 1; fi; \
    echo "inherited conflicts (unchanged):"; cat /tmp/check-before.txt; \
    python3 -c "import vllm, llmcompressor, compressed_tensors, transformers, datasets; \
from llmcompressor import oneshot; \
from llmcompressor.modifiers.quantization import GPTQModifier; \
from llmcompressor.modifiers.awq import AWQModifier; \
print('vllm', vllm.__version__, 'llmcompressor', llmcompressor.__version__, 'transformers', transformers.__version__)"; \
    rm -f /tmp/requirements.lock /tmp/check-before.txt /tmp/check-after.txt

# Non-root (office-k3s's audit): the base's own `vllm` user, UID 2000 / GID 0, created in vllm-runtime-base with a group-0-writable
# /home/vllm, the same user vLLM's vllm-openai-nonroot target uses (UID 1000 is Ubuntu 24.04's `ubuntu`). HOME and the
# library caches (HF_HOME, VLLM_CACHE_ROOT, triton, torch inductor) resolve under it. A cluster Job runs this UID with a
# read-only root filesystem and points HOME / the caches at its own emptyDirs.
ENV HOME=/home/vllm
USER 2000:0
WORKDIR /home/vllm

ENTRYPOINT ["vllm", "serve"]
