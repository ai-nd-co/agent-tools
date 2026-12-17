# The Prosell LoRA training image with a C compiler: the image the k3s-gpu-cluster training Job already uses
# (llama.cpp's server-cuda12-b11783: Ubuntu 24.04, CUDA 12.8.1 userland, python3 3.12), by its multi-arch index digest,
# plus gcc / libc6-dev / python3.12-dev (Triton builds its launchers with a C compiler and Python.h, so Liger kernels and
# torch.compile run; the plain image fails with "Failed to find C compiler") and run 38's whole Python stack baked in
# (requirements.lock: torch 2.9.1+cu128, transformers 4.57.6, peft 0.18.1, triton 3.5.1, liger-kernel 0.6.4, each by
# version and wheel sha256). Nothing is installed at run time (office-k3s's rule): the Job points PYTHONPATH at
# /opt/lora-py instead of run.sh's pip step onto the PVC. g++ too: Inductor's CPU code (and the workflow's CPU
# torch.compile smoke) is C++.
#
# apt reads Ubuntu's archive as of fixed snapshots (snapshot.ubuntu.com), so a rebuild gets the same gcc and headers,
# and nothing of the base is upgraded (the step fails if any installed package changes version). The base's packages come
# from two dates: libc6 2.39-0ubuntu8.3 and zlib1g 1:1.3.dfsg-3.1ubuntu2.1 from its Ubuntu layer (2025-01-27), python3.12
# 3.12.3-1ubuntu0.17 from llama.cpp's apt layer (2026-10-21 ~04:35Z). So both snapshots are sources, and libc6-dev,
# libc-dev-bin and zlib1g-dev are pinned to the installed libc6 / zlib1g versions (a newer -dev would pull a newer libc6).
# Every other source (NVIDIA's CUDA repo: no snapshots, and no CUDA package changes) is set aside for that step.
# pip itself is the pinned wheel run.sh uses.
#
# Use (k3s-gpu-cluster, a later PR): image <this>@sha256:... with imagePullSecrets prosell-lora-train-ghcr-pull (the
# package is private, as the vllm-llmcompressor image); PYTHONPATH=/opt/lora-py; unset LD_LIBRARY_PATH as run.sh does
# (torch ships its own CUDA libraries); CC is gcc on PATH. No model is baked in.
FROM ghcr.io/ggml-org/llama.cpp:server-cuda12-b11783@sha256:1bacc872b168d2d10bfd8c220336f5a2cd464c07605936ec146ee5198832ffce

ARG APT_SNAPSHOT=20261021T040000Z
ARG APT_SNAPSHOT_BASE=20250127T000000Z

RUN set -eu; \
    dpkg-query -W -f='${Package}:${Architecture} ${Version}\n' | sort > /tmp/dpkg-before; \
    libc="$(dpkg-query -W -f='${Version}' libc6)"; zlib="$(dpkg-query -W -f='${Version}' zlib1g)"; \
    mkdir /tmp/apt-aside; mv /etc/apt/sources.list.d /tmp/apt-aside/; mkdir /etc/apt/sources.list.d; \
    if [ -e /etc/apt/sources.list ]; then mv /etc/apt/sources.list /tmp/apt-aside/; fi; \
    printf '%s\n' 'Types: deb' \
      "URIs: https://snapshot.ubuntu.com/ubuntu/$APT_SNAPSHOT/ https://snapshot.ubuntu.com/ubuntu/$APT_SNAPSHOT_BASE/" \
      'Suites: noble noble-updates noble-security' 'Components: main' \
      'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' > /etc/apt/sources.list.d/snapshot.sources; \
    apt-get update; \
    apt-get install -y --no-install-recommends gcc g++ python3.12-dev \
      "libc6-dev=$libc" "libc-dev-bin=$libc" "zlib1g-dev=$zlib"; \
    rm -r /etc/apt/sources.list.d; mv /tmp/apt-aside/sources.list.d /etc/apt/; \
    if [ -e /tmp/apt-aside/sources.list ]; then mv /tmp/apt-aside/sources.list /etc/apt/; fi; rmdir /tmp/apt-aside; \
    rm -rf /var/lib/apt/lists/*; \
    dpkg-query -W -f='${Package}:${Architecture} ${Version}\n' | sort > /tmp/dpkg-after; \
    changed="$(comm -23 /tmp/dpkg-before /tmp/dpkg-after)"; rm -f /tmp/dpkg-before /tmp/dpkg-after; \
    [ -z "$changed" ] || { echo "the apt step changed base packages:" >&2; echo "$changed" >&2; exit 1; }; \
    echo "base packages unchanged; libc6 $libc, zlib1g $zlib, python3.12 $(dpkg-query -W -f='${Version}' python3.12)"; \
    gcc --version | head -1; g++ --version | head -1; \
    test -f /usr/include/python3.12/Python.h

COPY docker/lora-train/requirements.lock /tmp/requirements.lock

# run.sh's pip: pip 25.3's wheel by sha256, then the lock with no resolution. torch from the PyTorch cu128 index, the
# rest from PyPI; every file must match its hash.
RUN set -eu; \
    curl -fsSL -o /tmp/pip-25.3-py3-none-any.whl \
      https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/pip-25.3-py3-none-any.whl; \
    echo "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd  /tmp/pip-25.3-py3-none-any.whl" | sha256sum -c -; \
    python3 /tmp/pip-25.3-py3-none-any.whl/pip install -q --no-cache-dir --no-deps --require-hashes --only-binary :all: \
      --target /opt/lora-py --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple \
      -r /tmp/requirements.lock; \
    sha256sum /tmp/requirements.lock | cut -d' ' -f1 > /opt/lora-py/.requirements-lock-sha256; \
    chmod -R a+rX /opt/lora-py; \
    rm -f /tmp/pip-25.3-py3-none-any.whl /tmp/requirements.lock; \
    env -u LD_LIBRARY_PATH PYTHONPATH=/opt/lora-py python3 -c "import torch, transformers, peft, triton, liger_kernel; \
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'triton', triton.__version__)"

ENV PYTHONPATH=/opt/lora-py
# The Job's uid (it sets runAsUser 65532 itself; this keeps any other use non-root). No passwd entry: the Job sets
# USER/LOGNAME for torch's getpass lookup.
USER 65532:65532
# the Job runs its own command (/bin/sh /job/run.sh) as uid 65532 with a read-only root: no entrypoint of llama-server
ENTRYPOINT []
CMD ["/bin/bash"]
