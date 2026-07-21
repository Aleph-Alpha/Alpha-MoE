# Alpha-MoE SGLang H200 campaign

This directory is the replay bundle for the SGLang PR #14238 reproduction,
current-SGLang Alpha-MoE port, bounded kernel search, correctness checks, and
TP4 Serving A/B campaign.

The source of truth is raw data plus append-only ledgers. Generated CSV, JSON,
Markdown, and HTML files must be produced only by `scripts/regenerate.py`.
Failed, unsupported, invalid, unstable, and incomplete runs are retained and
are never ranked.

The final `manifest.json` is written once all runtime identities are known and
then sealed by SHA-256 in `manifest.sha256`. Until then,
`manifest.template.json` documents the required immutable fields.

## Current-SGLang TP4 H200 replay harness

Run from the artifact root on `mexico2` after copying this directory to the
remote artifact root recorded in `inputs/serving_campaign.json`.

Dry-run without Docker/GPU access:

```bash
python3 scripts/run_current_tp4_campaign.py --dry-run --dry-run-json
```

Fetch GSM8K explicitly once; evaluation never downloads implicitly:

```bash
python3 scripts/gsm8k_eval.py fetch \
  --output inputs/gsm8k_test.jsonl \
  --expected-sha256 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
python3 scripts/gsm8k_eval.py verify \
  --data-path inputs/gsm8k_test.jsonl \
  --expected-sha256 3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14
```

Before executing GSM8K or serving phases, keep the local dataset SHA-256 equal
to the pinned `inputs/serving_campaign.json` value. Execution fails closed on a
dataset mismatch.

At pinned SGLang commit `247b633`, `Qwen3NextForCausalLM` is explicitly marked
as incompatible with piecewise CUDA graphs. The campaign therefore requires
successful full decode CUDA-graph capture and proves that piecewise prefill
graphs were auto-disabled in both `/server_info` and the startup log. It does
not use the testing-only `--enforce-piecewise-cuda-graph` override.

Full sequential campaign:

```bash
python3 scripts/run_current_tp4_campaign.py
```

Recovery examples preserve existing raw records and do not overwrite measured
repeat slots:

```bash
python3 scripts/run_current_tp4_campaign.py --backends alpha_moe_decode --phases token_alignment,gsm8k
python3 scripts/run_current_tp4_campaign.py --backends alpha_moe_decode --phases serving --regimes long_prefill --repeats 2,3
```

Smoke-only checks must run in a separate copied artifact root, not the canonical
raw paths. They are marked `scope=smoke`, cannot satisfy the full audit, and
must not be ranked. The smoke-serving form below runs one diagnostic
`bench_serving` repeat so command shape and metric-schema validation are
exercised; nonzero/incomplete campaign status is expected even when every
diagnostic step passes.

```bash
python3 scripts/run_current_tp4_campaign.py \
  --backends triton \
  --regimes interactive \
  --repeats 1 \
  --token-alignment-limit 1 \
  --gsm8k-limit 20 \
  --allow-smoke-serving
```
