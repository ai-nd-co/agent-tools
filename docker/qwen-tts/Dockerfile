# agent-tools tts-server with Qwen3-TTS on a CUDA card: the Agent Hub's Listen voice, English and
# Russian. Same server, same Bearer key and same OpenAI body as docker/tts-server, its own path.
#
# Measured on an RTX 3060 on 2026-12-29 (k3s-gpu-cluster docs/32-speech.md): 3.3 GB of the card at
# rest, 3.5 at the peak, five times faster than speech, 0.13 s to the first sound.
#
# The weights (2.3 GB, Apache-2.0: Serveurperso/Qwen3-TTS-GGUF, made from
# Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) are NOT in the image: they lie on a volume, so that a new
# image does not move them again. AGENT_TOOLS_QWEN_TALKER and AGENT_TOOLS_QWEN_CODEC name the files.
#
# Run:  docker run --gpus all -v /models:/models:ro -e API_KEY=<64 hex> -p 8081:8081 <image>
#       curl -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
#            -d '{"model":"qwen3-tts","voice":"aiden","input":"Готово. It works."}' \
#            http://127.0.0.1:8081/v1/audio/speech-qwen --output ready.wav

# trixie: the engine's wheel needs glibc 2.39
FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AGENT_TOOLS_QWEN_TALKER=/models/qwen-talker-1.7b-customvoice-Q8_0.gguf \
    AGENT_TOOLS_QWEN_CODEC=/models/qwen-tokenizer-12hz-Q8_0.gguf \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cuda_runtime/lib

RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY docker/qwen-tts/requirements.txt ./
RUN pip install --no-deps --require-hashes --only-binary :all: -r requirements.txt \
    && pip install "numpy>=1.26.0" "httpx>=0.28.1" "cryptography>=44.0.0" "qrcode>=8.0"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

USER app
EXPOSE 8081
ENTRYPOINT ["agent-tools", "tts-server", "--host", "0.0.0.0", "--bind-any", "--port", "8081", \
            "--token-env", "API_KEY", "--engines", "qwen", "--device", "cuda"]
