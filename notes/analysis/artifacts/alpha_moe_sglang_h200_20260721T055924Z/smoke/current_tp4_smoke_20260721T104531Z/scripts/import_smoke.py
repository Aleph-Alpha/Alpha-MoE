import sys

from sglang.srt.layers.moe.moe_runner.runner import MoeRunner  # noqa: F401


forbidden = (
    "alpha_moe",
    "alpha_moe_python",
    "sglang.srt.layers.moe.moe_runner.alpha_moe",
)
imported = [
    name
    for name in sys.modules
    if any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden)
]
if imported:
    raise RuntimeError(f"Default runner path eagerly imported Alpha-MoE: {imported}")

print("DEFAULT_LAZY_IMPORT_OK")
