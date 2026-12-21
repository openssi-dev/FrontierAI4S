FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_NO_INDEX=1
RUN apt-get update && apt-get install -y --no-install-recommends bubblewrap libseccomp2 procps util-linux && \
    rm -rf /var/lib/apt/lists/* && useradd -u 10001 -m runner
COPY environment/runtime/requirements.txt /opt/runtime/requirements.txt
RUN PIP_NO_INDEX=0 pip install --no-cache-dir -r /opt/runtime/requirements.txt && \
    PIP_NO_INDEX=0 pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.9.1
COPY tests/main_verifier.py tests/feedback.py tests/isolation.py tests/test.sh /tests/
COPY environment/evaluation/dataset.py environment/evaluation/experimental.py environment/evaluation/score.py environment/evaluation/files.py /opt/pde-surrogate/evaluation/
COPY environment/data/training.lock.json environment/data/evaluation.lock.json /opt/pde-surrogate/data/
RUN mkdir /private && chmod 700 /tests /private /opt/pde-surrogate && chmod +x /tests/test.sh
