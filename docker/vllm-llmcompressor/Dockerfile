# vLLM 0.35.0 plus llm-compressor 0.15.0: the image for Prosell's serving-speed screening (k3s-gpu-cluster, a Job on
# office-pc's GPU0). It quantizes the merged run 37 e3 MiLMMT-46-4B to W4A16 (GPTQ / AWQ, compressed-tensors format) and
# serves the result with vLLM, so the 4-bit engine arms need no pip at run time (office-k3s's rule: installs live in
# images, pinned).
#
# Base: the official vllm/vllm-openai v0.35.0 image by its multi-arch index digest (Docker Hub, 12-10). Added: exactly the
# packages in requirements.lock, by version and sha256, with no dependency resolution (--no-deps --require-hashes); the
# build fails if `uv pip check` finds a missing or conflicting dependency, or if the imports below fail. No model is
# baked in: the Job brings the weights from the cluster's own storage.
#
# Run (as the cluster does): docker run --gpus all <image> python3 -c "import llmcompressor"   # quantize step
#                            docker run --gpus all <image> vllm serve /models/<dir> ...          # serve step
FROM vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

COPY docker/vllm-llmcompressor/requirements.lock /tmp/requirements.lock

# uv is the base image's own installer (vLLM's Dockerfile installs its pins the same way)
RUN uv pip install --system --no-deps --require-hashes --only-binary :all: -r /tmp/requirements.lock \
    && uv pip check --system \
    && python3 -c "import vllm, llmcompressor, compressed_tensors, transformers, datasets; \
from llmcompressor import oneshot; \
from llmcompressor.modifiers.quantization import GPTQModifier; \
from llmcompressor.modifiers.awq import AWQModifier; \
print('vllm', vllm.__version__, 'llmcompressor', llmcompressor.__version__, 'transformers', transformers.__version__)" \
    && rm -f /tmp/requirements.lock

ENTRYPOINT ["vllm", "serve"]
