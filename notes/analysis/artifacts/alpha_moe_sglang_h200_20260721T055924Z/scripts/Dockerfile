# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=research/sglang-baseline:a1e33474bfad
FROM ${BASE_IMAGE}

ARG SGLANG_COMMIT
ARG ALPHA_MOE_COMMIT
ARG CAMPAIGN_ID
ARG SGL_KERNEL_SPEC

COPY --from=alpha_moe / /opt/pinned/alpha_moe

ENV MAX_JOBS=8
ENV PYTHONPATH=/opt/pinned/sglang/python

RUN cd /opt/pinned/alpha_moe \
    && python3 -m pip install --no-build-isolation .

RUN python3 -m pip uninstall -y sgl-kernel sglang-kernel \
    && python3 -m pip install --no-deps "${SGL_KERNEL_SPEC}"

COPY --from=sglang / /opt/pinned/sglang

RUN python3 -m pip install --no-deps -e /opt/pinned/sglang/python

RUN python3 -c "import torch; import alpha_moe, alpha_moe_python, sglang; assert hasattr(torch.ops.alpha_moe, 'fused_moe_w8a8_up_down')"

LABEL org.opencontainers.image.source="https://github.com/Aleph-Alpha/Alpha-MoE" \
      org.opencontainers.image.revision="${SGLANG_COMMIT}" \
      ai.alpha-moe.commit="${ALPHA_MOE_COMMIT}" \
      ai.alpha-moe.campaign="${CAMPAIGN_ID}" \
      ai.sglang.base-image="research/sglang-baseline:a1e33474bfad"

WORKDIR /opt/pinned/sglang
