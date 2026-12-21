FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_NO_INDEX=1
COPY environment/runtime/requirements.txt /opt/runtime/requirements.txt
RUN PIP_NO_INDEX=0 pip install --no-cache-dir -r /opt/runtime/requirements.txt &&     PIP_NO_INDEX=0 pip install --no-cache-dir --index-url "$TORCH_INDEX" torch==2.9.1
COPY instruction.md /workspace/instruction.md
COPY environment/contract.md /workspace/contract.md
COPY environment/evaluation/pde_io.py environment/evaluation/request_feedback.py /workspace/evaluation/
COPY environment/baseline/ /workspace/baseline/
COPY environment/data/prepare_training.py environment/data/training.lock.json /workspace/corpus/
COPY environment/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p /workspace/submission /workspace/research
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
