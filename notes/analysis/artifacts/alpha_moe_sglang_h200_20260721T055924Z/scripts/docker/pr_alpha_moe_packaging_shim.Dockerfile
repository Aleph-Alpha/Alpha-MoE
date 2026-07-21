ARG BASE_IMAGE
FROM ${BASE_IMAGE}

RUN set -eux; \
    wrapper=/opt/pinned/alpha_moe/alpha_moe_ops.py; \
    package_dir="$(python3 -c 'import alpha_moe_python; print(next(iter(alpha_moe_python.__path__)))')"; \
    test -f "${wrapper}"; \
    test ! -e "${package_dir}/alpha_moe_ops.py"; \
    ln -s "${wrapper}" "${package_dir}/alpha_moe_ops.py"; \
    python3 -c "import torch; from alpha_moe_python.alpha_moe_ops import fused_moe_w8a8_up_down; assert callable(fused_moe_w8a8_up_down); assert hasattr(torch.ops.alpha_moe, 'fused_moe_w8a8_up_down')"

LABEL ai.alpha-moe.packaging-shim="site-package alpha_moe_python.alpha_moe_ops -> pinned root wrapper"
