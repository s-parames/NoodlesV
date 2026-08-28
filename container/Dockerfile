# Purpose: this project's own submission container, mirroring the shipped baseline's own
# reference Dockerfile structure (external/autoPETV/nnunet-baseline/Dockerfile) but pointing at
# our own script/checkpoint/dependencies instead. Matches the OFFICIAL grand-challenge I/O contract
# (see 01_container_predict.py's own docstring for the full contract + verification history).
#
# FIXED 2026-07-31 (previously a known, documented gap): 01_container_predict.py used to hardcode
# PREPROC_ROOT=/ephemeral_nnunet/... and RESULTS_ROOT=/workspace/AutoPETV/results/... -- both THIS
# POD's own paths, not anything that exists inside a real container built from this file. Fixed by
# reading from /opt/algorithm/artifacts/ instead, and COPYing the three real artifacts
# (nnUNetPlans.json, dataset.json, checkpoint_final.pth) into build_artifacts/ before building --
# see scripts/session_04_inference_backend/README.md (or the build command below) for exactly how.
#
# Build from the repository root after placing the two checkpoints in
# container/build_artifacts/ (see weights/README.md).
#
# Matching torch/CUDA version confirmed directly against this pod's actual working venv (torch
# 2.6.0+cu124, see docs/03_nnunet_training_playbook.md's torch/driver-mismatch entries) rather than
# assumed -- this Dockerfile's base image matches that exactly, unlike the baseline's own
# Dockerfile which was written for ITS OWN training environment, not necessarily ours.

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

RUN groupadd -r algorithm && \
    useradd -m --no-log-init -r -g algorithm algorithm && \
    mkdir -p /opt/algorithm /opt/algorithm/artifacts /input /output /output/images/tumor-lesion-segmentation && \
    chown -R algorithm:algorithm /opt/algorithm /input /output

USER algorithm
WORKDIR /opt/algorithm
ENV PATH="/home/algorithm/.local/bin:${PATH}"

COPY --chown=algorithm:algorithm container/requirements.txt /opt/algorithm/
COPY --chown=algorithm:algorithm container/01_container_predict.py /opt/algorithm/
# Keep the runtime image self-contained even if a stale Docker Desktop file-sharing layer is
# encountered: the inference script requires this import for click heatmap rasterization.
RUN grep -q 'from scipy.ndimage import gaussian_filter' /opt/algorithm/01_container_predict.py || \
    sed -i '/^import torch$/a from scipy.ndimage import gaussian_filter' /opt/algorithm/01_container_predict.py
# Real trained artifacts -- see build_artifacts/README.md for how these are (re)generated from a
# training pod; NOT checked into git (large binary checkpoint), must exist locally before building.
COPY --chown=algorithm:algorithm container/build_artifacts/nnUNetPlans.json /opt/algorithm/artifacts/
COPY --chown=algorithm:algorithm container/build_artifacts/dataset.json /opt/algorithm/artifacts/
COPY --chown=algorithm:algorithm container/build_artifacts/checkpoint_final.pth /opt/algorithm/artifacts/
COPY --chown=algorithm:algorithm container/build_artifacts/checkpoint_fold1_final.pth /opt/algorithm/artifacts/

RUN python -m pip install --user -U pip && \
    python -m pip install --user -r requirements.txt

ENTRYPOINT ["python", "/opt/algorithm/01_container_predict.py"]
