# Alpha-MoE SGLang H200 replay report

## Outcome

- Current SGLang Serving: **success**, 25/25 cells and 75/75 measured repeats.
- Original PR Serving replay: **success**, 10/10 cells and 30/30 measured repeats.
- Full current correctness gates: **success**.
- Runtime, image, backend-resolution, GPU-order, and CUDA Graph evidence: **success**.
- Original upstream PR correctness reproduced **4367/4368**; the retained failure is a negative result, not hidden by the upstream script's zero exit code.
- Optimization stopped by `three_consecutive_non_frontier` after 3 optimized candidates. The evidence frontier remained `alpha_moe_original`; no optimized-kernel performance improvement is claimed.
- GPU leases released: **True**.

## Immutable identities

| Identity | Value |
|---|---|
| Alpha-MoE commit | `0fbed62bdda3702fd5d4b8c497e68746f0304c3a` |
| Current SGLang commit | `247b633718da744f6eb9769439a13124d113a72e` |
| Model | `Qwen/Qwen3-Next-80B-A3B-Thinking-FP8` |
| Model revision | `1a28d48a94e799860201879be67616b9e21c4bd2` |
| Current image ID | `sha256:d7d640d02c9dec9f47d8a353c17c6f8db55c74d5c567150f8f0ba06eda585c70` |
| Original PR image ID | `sha256:1f5411bbeae47a22235b1509f198e338f4de666e45faa637c65b7f8d9b5c036a` |
| Measured PR packaging image ID | `sha256:bc19cef2e9e971120219b81cb5a90b13b79480b9732bdc0bf97eb4364ac95f1e` |
| Host | `aifx-clou000002` |
| TP4 GPU UUIDs | `GPU-fea36592-5efe-1473-93d5-fb4234732d1c, GPU-4d59ba77-214f-8497-b3d5-633c2daec974, GPU-4ef95a9f-42e7-d269-9750-3a01ba92edb4, GPU-09be9e7c-fadf-d2d4-69de-f4815fcc22e3` |
| CUDA Graph policy | full decode enabled; piecewise prefill auto-disabled by model compatibility |
| Local artifact root | `C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z` |
| Remote artifact root | `/home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z` |

## Current SGLang token alignment

| Backend | Status | Scope | Matched prompts | Compare | Seed | Token-ID methods | Raw |
|---|---|---|---|---|---|---|---|
| triton | success | full | 7/7 | baseline | 20260720 | server_output_ids | [raw](../raw/current_serving/triton/token_alignment.jsonl) |
| alpha_moe_original | success | full | 7/7 | success | 20260720 | server_output_ids | [raw](../raw/current_serving/alpha_moe_original/token_alignment.jsonl) |
| alpha_moe_all_m | success | full | 7/7 | success | 20260720 | server_output_ids | [raw](../raw/current_serving/alpha_moe_all_m/token_alignment.jsonl) |
| alpha_moe_decode | success | full | 7/7 | success | 20260720 | server_output_ids | [raw](../raw/current_serving/alpha_moe_decode/token_alignment.jsonl) |
| alpha_moe_prefill | success | full | 7/7 | success | 20260720 | server_output_ids | [raw](../raw/current_serving/alpha_moe_prefill/token_alignment.jsonl) |

The first full attempt intentionally remains in the bundle: Triton completed,
but every Alpha-MoE variant diverged on at least one long greedy trajectory and
was blocked before ranking. Attempt 2 passed 4/5 backends and retained its
single all-M mismatch. The final exact corpus was fixed before the final
recovery at `2026-07-21T12:42:53Z`. Original SHA-256:
`1973b60c000d51959b3102ad63da7c9237240bb8798aebc47f9a8a65ceaccaa0`; attempt-2
SHA-256: `a375c5c892d6ff3f3c96f171eacf98a24e3131669c719e489eca593d108c3af6`; final
SHA-256: `306cfd729d0ac3475af75ac6a7949f99f0c4bb7903dd32f2b0c0bf2c1da6835a`. No
tolerance or tokenizer fallback was introduced. Preserved evidence:
[failed compare](../raw/current_serving/alpha_moe_original/attempts/token_alignment_attempt01/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt01/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_decode/attempts/token_alignment_attempt01/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_prefill/attempts/token_alignment_attempt01/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_original/attempts/token_alignment_attempt02/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt02/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_decode/attempts/token_alignment_attempt02/token_alignment_compare.json), [failed compare](../raw/current_serving/alpha_moe_prefill/attempts/token_alignment_attempt02/token_alignment_compare.json).

## Current SGLang GSM8K

| Backend | Status | Total | Invalid | Correct | Accuracy | Accuracy floor | Request failures | Gate | Raw |
|---|---|---|---|---|---|---|---|---|---|
| triton | success | 1314 | 0 | 1207 | 0.9186 | 0.9086 | 0 | True | [raw](../raw/current_serving/triton/gsm8k.jsonl) |
| alpha_moe_original | success | 1314 | 0 | 1204 | 0.9163 | 0.9086 | 0 | True | [raw](../raw/current_serving/alpha_moe_original/gsm8k.jsonl) |
| alpha_moe_all_m | success | 1314 | 0 | 1214 | 0.9239 | 0.9086 | 0 | True | [raw](../raw/current_serving/alpha_moe_all_m/gsm8k.jsonl) |
| alpha_moe_decode | success | 1314 | 0 | 1206 | 0.9178 | 0.9086 | 0 | True | [raw](../raw/current_serving/alpha_moe_decode/gsm8k.jsonl) |
| alpha_moe_prefill | success | 1314 | 0 | 1207 | 0.9186 | 0.9086 | 0 | True | [raw](../raw/current_serving/alpha_moe_prefill/gsm8k.jsonl) |

## Current SGLang Serving A/B

Primary-metric speedup is direction-correct: baseline/candidate for lower-is-better metrics and candidate/baseline for higher-is-better metrics. Incomplete cells are not ranked. Pareto frontier: `alpha_moe_all_m, alpha_moe_decode, alpha_moe_original`.

| Backend | Regime | Status | Repeats | Primary metric | Mean | Sample std | CV | Direction-correct speedup | TTFT mean (ms) | TPOT mean (ms) | Output tok/s | Request/s | Input tok/s | E2E mean (ms) | Raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| triton | interactive | success | 3 | mean_ttft_ms | 116.4098 | 1.1194 | 0.0096 | 1.0000 | 116.4098 | 4.5552 | 123.2575 | 3.8518 | 246.5151 | 257.6213 | [raw directory](../raw/current_serving/triton/interactive) |
| triton | batched_decode | success | 3 | output_throughput | 534.5054 | 26.2975 | 0.0492 | 1.0000 | 243.7227 | 5.6039 | 534.5054 | 4.1758 | 534.5054 | 955.4222 | [raw directory](../raw/current_serving/triton/batched_decode) |
| triton | long_prefill | success | 3 | mean_ttft_ms | 128.4663 | 16.4884 | 0.1283 | 1.0000 | 128.4663 | 4.6535 | 116.6302 | 3.6447 | 7464.3330 | 272.7253 | [raw directory](../raw/current_serving/triton/long_prefill) |
| triton | high_concurrency | success | 3 | output_throughput | 762.9342 | 64.2870 | 0.0843 | 1.0000 | 247.9531 | 6.6270 | 762.9342 | 11.9208 | 762.9342 | 665.4523 | [raw directory](../raw/current_serving/triton/high_concurrency) |
| triton | mixed_prefill | success | 3 | mean_e2e_latency_ms | 759.1676 | 50.3107 | 0.0663 | 1.0000 | 146.9578 | 6.8654 | 255.5796 | 2.8717 | 962.4917 | 759.1676 | [raw directory](../raw/current_serving/triton/mixed_prefill) |
| alpha_moe_original | interactive | success | 3 | mean_ttft_ms | 105.8804 | 2.3512 | 0.0222 | 1.0994 | 105.8804 | 4.6364 | 127.2258 | 3.9758 | 254.4516 | 249.6078 | [raw directory](../raw/current_serving/alpha_moe_original/interactive) |
| alpha_moe_original | batched_decode | success | 3 | output_throughput | 604.2115 | 21.1100 | 0.0349 | 1.1304 | 200.6145 | 5.0682 | 604.2115 | 4.7204 | 604.2115 | 844.2763 | [raw directory](../raw/current_serving/alpha_moe_original/batched_decode) |
| alpha_moe_original | long_prefill | success | 3 | mean_ttft_ms | 116.5383 | 17.1364 | 0.1470 | 1.1024 | 116.5383 | 4.7210 | 120.9236 | 3.7789 | 7739.1129 | 262.8900 | [raw directory](../raw/current_serving/alpha_moe_original/long_prefill) |
| alpha_moe_original | high_concurrency | success | 3 | output_throughput | 896.7222 | 76.8743 | 0.0857 | 1.1754 | 230.5103 | 5.3442 | 896.7222 | 14.0113 | 896.7222 | 567.1938 | [raw directory](../raw/current_serving/alpha_moe_original/high_concurrency) |
| alpha_moe_original | mixed_prefill | success | 3 | mean_e2e_latency_ms | 756.9329 | 133.6027 | 0.1765 | 1.0030 | 158.0009 | 6.7228 | 259.0082 | 2.9102 | 975.4036 | 756.9329 | [raw directory](../raw/current_serving/alpha_moe_original/mixed_prefill) |
| alpha_moe_all_m | interactive | success | 3 | mean_ttft_ms | 108.4332 | 3.5646 | 0.0329 | 1.0736 | 108.4332 | 4.9414 | 121.4273 | 3.7946 | 242.8546 | 261.6166 | [raw directory](../raw/current_serving/alpha_moe_all_m/interactive) |
| alpha_moe_all_m | batched_decode | success | 3 | output_throughput | 570.2647 | 20.5868 | 0.0361 | 1.0669 | 208.3215 | 5.4038 | 570.2647 | 4.4552 | 570.2647 | 894.6091 | [raw directory](../raw/current_serving/alpha_moe_all_m/batched_decode) |
| alpha_moe_all_m | long_prefill | success | 3 | mean_ttft_ms | 121.6872 | 16.1907 | 0.1331 | 1.0557 | 121.6872 | 5.0453 | 114.1970 | 3.5687 | 7308.6076 | 278.0922 | [raw directory](../raw/current_serving/alpha_moe_all_m/long_prefill) |
| alpha_moe_all_m | high_concurrency | success | 3 | output_throughput | 903.5894 | 8.6389 | 0.0096 | 1.1844 | 204.9333 | 5.6090 | 903.5894 | 14.1186 | 903.5894 | 558.3026 | [raw directory](../raw/current_serving/alpha_moe_all_m/high_concurrency) |
| alpha_moe_all_m | mixed_prefill | success | 3 | mean_e2e_latency_ms | 795.3971 | 115.7191 | 0.1455 | 0.9545 | 158.2420 | 7.1454 | 248.9831 | 2.7976 | 937.6498 | 795.3971 | [raw directory](../raw/current_serving/alpha_moe_all_m/mixed_prefill) |
| alpha_moe_decode | interactive | success | 3 | mean_ttft_ms | 103.7683 | 1.2077 | 0.0116 | 1.1218 | 103.7683 | 4.9649 | 123.2327 | 3.8510 | 246.4654 | 257.6801 | [raw directory](../raw/current_serving/alpha_moe_decode/interactive) |
| alpha_moe_decode | batched_decode | success | 3 | output_throughput | 566.0277 | 31.1781 | 0.0551 | 1.0590 | 212.3624 | 5.4288 | 566.0277 | 4.4221 | 566.0277 | 901.8182 | [raw directory](../raw/current_serving/alpha_moe_decode/batched_decode) |
| alpha_moe_decode | long_prefill | success | 3 | mean_ttft_ms | 119.2107 | 17.2801 | 0.1450 | 1.0776 | 119.2107 | 5.0435 | 115.3896 | 3.6059 | 7384.9325 | 275.5599 | [raw directory](../raw/current_serving/alpha_moe_decode/long_prefill) |
| alpha_moe_decode | high_concurrency | success | 3 | output_throughput | 917.8532 | 5.3710 | 0.0059 | 1.2031 | 201.1096 | 5.5307 | 917.8532 | 14.3415 | 917.8532 | 549.5407 | [raw directory](../raw/current_serving/alpha_moe_decode/high_concurrency) |
| alpha_moe_decode | mixed_prefill | success | 3 | mean_e2e_latency_ms | 787.5710 | 136.0683 | 0.1728 | 0.9639 | 151.8679 | 7.1933 | 252.7205 | 2.8396 | 951.7246 | 787.5710 | [raw directory](../raw/current_serving/alpha_moe_decode/mixed_prefill) |
| alpha_moe_prefill | interactive | success | 3 | mean_ttft_ms | 108.8963 | 0.8245 | 0.0076 | 1.0690 | 108.8963 | 4.9852 | 120.5288 | 3.7665 | 241.0576 | 263.4379 | [raw directory](../raw/current_serving/alpha_moe_prefill/interactive) |
| alpha_moe_prefill | batched_decode | success | 3 | output_throughput | 561.2140 | 30.2449 | 0.0539 | 1.0500 | 216.7322 | 5.4599 | 561.2140 | 4.3845 | 561.2140 | 910.1352 | [raw directory](../raw/current_serving/alpha_moe_prefill/batched_decode) |
| alpha_moe_prefill | long_prefill | success | 3 | mean_ttft_ms | 119.3960 | 14.0907 | 0.1180 | 1.0760 | 119.3960 | 5.0523 | 115.0468 | 3.5952 | 7362.9929 | 276.0167 | [raw directory](../raw/current_serving/alpha_moe_prefill/long_prefill) |
| alpha_moe_prefill | high_concurrency | success | 3 | output_throughput | 864.2459 | 79.9845 | 0.0925 | 1.1328 | 231.0958 | 5.6676 | 864.2459 | 13.5038 | 864.2459 | 588.1567 | [raw directory](../raw/current_serving/alpha_moe_prefill/high_concurrency) |
| alpha_moe_prefill | mixed_prefill | success | 3 | mean_e2e_latency_ms | 801.9423 | 124.2565 | 0.1549 | 0.9467 | 159.4991 | 7.1989 | 247.2527 | 2.7781 | 931.1332 | 801.9423 | [raw directory](../raw/current_serving/alpha_moe_prefill/mixed_prefill) |

## Original PR base/head Serving replay

The same TP4 UUID set, model revision, CUDA Graph policy, workload definitions, and non-MoE server arguments were used sequentially. Pareto frontier: `base_triton, pr_alpha_moe`.

The unchanged PR image failed before any PR-head measured cell because PR
`8834543` imports `alpha_moe_python.alpha_moe_ops`, while Alpha-MoE
`0fbed62` installs that exact wrapper at repository root. The original failure
is preserved at [server log](../raw/pr_reproduction/tp4_serving/pr_alpha_moe/server.log).
The measured retry used only the replayable site-package symlink in
[Dockerfile](../scripts/docker/pr_alpha_moe_packaging_shim.Dockerfile);
both pinned source commits, Torch/CUDA versions, model revision, GPU UUIDs, and
non-MoE arguments remained unchanged.

| Backend | Regime | Status | Repeats | Primary metric | Mean | Sample std | CV | Direction-correct speedup | TTFT mean (ms) | TPOT mean (ms) | Output tok/s | Request/s | Input tok/s | E2E mean (ms) | Raw |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_triton | interactive | success | 3 | mean_ttft_ms | 112.1986 | 0.8636 | 0.0077 | 1.0000 | 112.1986 | 6.2886 | 103.5918 | 3.2372 | 207.1836 | 307.1460 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/base_triton/interactive) |
| base_triton | batched_decode | success | 3 | output_throughput | 422.7886 | 49.0077 | 0.1159 | 1.0000 | 233.7580 | 7.7554 | 422.7886 | 3.3030 | 422.7886 | 1218.6950 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/base_triton/batched_decode) |
| base_triton | long_prefill | success | 3 | mean_ttft_ms | 137.0118 | 23.0602 | 0.1683 | 1.0000 | 137.0118 | 6.2803 | 96.1571 | 3.0049 | 6154.0513 | 331.6998 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/base_triton/long_prefill) |
| base_triton | high_concurrency | success | 3 | output_throughput | 663.9534 | 60.5490 | 0.0912 | 1.0000 | 231.5306 | 8.5302 | 663.9534 | 10.3743 | 663.9534 | 768.9334 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/base_triton/high_concurrency) |
| base_triton | mixed_prefill | success | 3 | mean_e2e_latency_ms | 989.3129 | 158.8211 | 0.1605 | 1.0000 | 168.5034 | 9.2966 | 213.7647 | 2.4019 | 805.0202 | 989.3129 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/base_triton/mixed_prefill) |
| pr_alpha_moe | interactive | success | 3 | mean_ttft_ms | 102.3800 | 1.8216 | 0.0178 | 1.0959 | 102.3800 | 5.7470 | 113.3291 | 3.5415 | 226.6581 | 280.5359 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/pr_alpha_moe/interactive) |
| pr_alpha_moe | batched_decode | success | 3 | output_throughput | 453.4103 | 56.5567 | 0.1247 | 1.0724 | 237.9836 | 7.0817 | 453.4103 | 3.5423 | 453.4103 | 1137.3585 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/pr_alpha_moe/batched_decode) |
| pr_alpha_moe | long_prefill | success | 3 | mean_ttft_ms | 123.3766 | 24.4438 | 0.1981 | 1.1105 | 123.3766 | 5.7712 | 105.4834 | 3.2964 | 6750.9345 | 302.2853 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/pr_alpha_moe/long_prefill) |
| pr_alpha_moe | high_concurrency | success | 3 | output_throughput | 768.3943 | 82.2053 | 0.1070 | 1.1573 | 229.7079 | 6.9045 | 768.3943 | 12.0062 | 768.3943 | 664.6909 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/pr_alpha_moe/high_concurrency) |
| pr_alpha_moe | mixed_prefill | success | 3 | mean_e2e_latency_ms | 1012.6516 | 353.9245 | 0.3495 | 0.9770 | 282.9155 | 8.2335 | 217.9475 | 2.4488 | 820.7725 | 1012.6516 | [raw directory](../raw/pr_reproduction/tp4_serving_attempt02_packaging_repair/pr_alpha_moe/mixed_prefill) |

## Kernel search and final candidates

Selection ranks complete correct candidates by raw slot geomean. No optimized candidate met the stricter evidence-frontier refresh gate.

| Candidate | Status | Correctness | Repeats/cell | All-M geomean (us) | Decode geomean (us) | Prefill geomean (us) | Refreshed frontier | Evidence frontier | Selected slot | Raw |
|---|---|---|---|---|---|---|---|---|---|---|
| alpha_moe_original | success | 40/40 | 3 | 108.5154 | 76.0970 | 137.4804 | True | True |  | [raw](../raw/alpha_moe_original_microbench.jsonl) |
| c01_prefill_stage3 | success | 40/40 | 3 | 107.4416 | 76.7341 | 134.4708 | False | False | alpha_moe_all_m | [raw](../raw/c01_prefill_stage3_microbench.jsonl) |
| c02_prefill_stage5 | success | 40/40 | 3 | 108.0601 | 74.7701 | 138.1308 | False | False | alpha_moe_decode | [raw](../raw/c02_prefill_stage5_microbench.jsonl) |
| c03_prefill_bn64_wn4 | success | 40/40 | 3 | 108.5397 | 75.7423 | 137.9608 | False | False | alpha_moe_prefill | [raw](../raw/c03_prefill_bn64_wn4_microbench.jsonl) |

## Original PR reproduction

- Upstream correctness: **failed**, 4367/4368. Failure: `FAIL: E=37, N=512, K=7168, tokens=128, block_m=8, bn=32, wn=8, stages=1 (mean_diff=5.00e-04, max_diff=2.54e-02)`. [Raw](../raw/pr_reproduction/full_upstream_correctness_20260721T101406Z/result_summary.log)
- Profiler-free CUDA-event performance equivalent: **success**, 36/36 correctness points and 216 measured rows. [Raw](../raw/pr_reproduction/performance_event_full_20260721T103715Z/results.jsonl)

## Preserved negative, failed, unsupported, and incomplete results

| Status | Reason | Relative raw path | Remote absolute path | Local absolute path |
|---|---|---|---|---|
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt01/token_alignment_compare.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt01/token_alignment_compare.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_all_m\attempts\token_alignment_attempt01\token_alignment_compare.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt02/token_alignment_compare.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_all_m/attempts/token_alignment_attempt02/token_alignment_compare.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_all_m\attempts\token_alignment_attempt02\token_alignment_compare.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_all_m/backend_status.attempt02.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_all_m/backend_status.attempt02.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_all_m\backend_status.attempt02.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_all_m/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_all_m/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_all_m\backend_status.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_decode/attempts/token_alignment_attempt01/token_alignment_compare.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_decode/attempts/token_alignment_attempt01/token_alignment_compare.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_decode\attempts\token_alignment_attempt01\token_alignment_compare.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_decode/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_decode/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_decode\backend_status.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_original/attempts/token_alignment_attempt01/token_alignment_compare.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_original/attempts/token_alignment_attempt01/token_alignment_compare.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_original\attempts\token_alignment_attempt01\token_alignment_compare.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_original/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_original/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_original\backend_status.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_prefill/attempts/token_alignment_attempt01/token_alignment_compare.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_prefill/attempts/token_alignment_attempt01/token_alignment_compare.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_prefill\attempts\token_alignment_attempt01\token_alignment_compare.json |
| failed | preserved non-success status | [raw](../raw/current_serving/alpha_moe_prefill/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/alpha_moe_prefill/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\alpha_moe_prefill\backend_status.json |
| failed | Fleet inventory timed out after 75s. | [raw](../raw/fleet/fleet_snapshot_0001_failed.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/fleet/fleet_snapshot_0001_failed.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\fleet\fleet_snapshot_0001_failed.json |
| failed | FAIL: E=37, N=512, K=7168, tokens=128, block_m=8, bn=32, wn=8, stages=1 (mean_diff=5.00e-04, max_diff=2.54e-02) | [raw](../raw/pr_reproduction/full_upstream_correctness_20260721T101406Z/result_summary.log) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/pr_reproduction/full_upstream_correctness_20260721T101406Z | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\pr_reproduction\full_upstream_correctness_20260721T101406Z |
| failed | Original PR imports alpha_moe_python.alpha_moe_ops, while pinned Alpha-MoE installs the exact wrapper at repository root. | [raw](../raw/pr_reproduction/packaging_shim/attempt01_bare_digest/build_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/pr_reproduction/packaging_shim/attempt01_bare_digest/build_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\pr_reproduction\packaging_shim\attempt01_bare_digest\build_status.json |
| failed | preserved non-success status | [raw](../raw/pr_reproduction/tp4_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/pr_reproduction/tp4_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\pr_reproduction\tp4_serving\campaign_status.json |
| failed | TimeoutError("server did not become ready: URLError(ConnectionRefusedError(111, 'Connection refused'))") | [raw](../raw/pr_reproduction/tp4_serving/pr_alpha_moe/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/pr_reproduction/tp4_serving/pr_alpha_moe/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\pr_reproduction\tp4_serving\pr_alpha_moe\backend_status.json |
| failed | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T100128Z/raw/current_serving/triton/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T100128Z/raw/current_serving/triton/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T100128Z\raw\current_serving\triton\backend_status.json |
| failed | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/triton/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/triton/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T102120Z\raw\current_serving\triton\backend_status.json |
| failed | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/triton/token_alignment_summary.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/triton/token_alignment_summary.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T102120Z\raw\current_serving\triton\token_alignment_summary.json |
| failed | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T104002Z/raw/current_serving/triton/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T104002Z/raw/current_serving/triton/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T104002Z\raw\current_serving\triton\backend_status.json |
| incomplete | preserved non-success status | [raw](../raw/current_serving/campaign_status.attempt02.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/campaign_status.attempt02.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\campaign_status.attempt02.json |
| incomplete | preserved non-success status | [raw](../raw/current_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/raw/current_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\raw\current_serving\campaign_status.json |
| incomplete | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T100128Z/raw/current_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T100128Z/raw/current_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T100128Z\raw\current_serving\campaign_status.json |
| incomplete | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T100753Z/raw/current_serving/triton/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T100753Z/raw/current_serving/triton/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T100753Z\raw\current_serving\triton\backend_status.json |
| incomplete | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T102120Z/raw/current_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T102120Z\raw\current_serving\campaign_status.json |
| incomplete | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T104002Z/raw/current_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T104002Z/raw/current_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T104002Z\raw\current_serving\campaign_status.json |
| incomplete | preserved non-success status | [raw](../smoke/current_tp4_smoke_20260721T104531Z/raw/current_serving/campaign_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T104531Z/raw/current_serving/campaign_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T104531Z\raw\current_serving\campaign_status.json |
| incomplete | smoke limit used; result cannot satisfy full correctness or ranking audit | [raw](../smoke/current_tp4_smoke_20260721T104531Z/raw/current_serving/triton/backend_status.json) | /home/t-chendili/git/Alpha-MoE-alpha-moe-sglang-h200-20260721T055924Z/notes/analysis/artifacts/alpha_moe_sglang_h200_20260721T055924Z/smoke/current_tp4_smoke_20260721T104531Z/raw/current_serving/triton/backend_status.json | C:\Users\t-chendili\git\copilot-worktrees\Alpha-MoE\lurkrazy-probable-lamp\notes\analysis\artifacts\alpha_moe_sglang_h200_20260721T055924Z\smoke\current_tp4_smoke_20260721T104531Z\raw\current_serving\triton\backend_status.json |

## Replay

```bash
python3 "$ARTIFACT_ROOT/scripts/regenerate.py" --manifest "$ARTIFACT_ROOT/manifest.json"
python3 "$ARTIFACT_ROOT/scripts/final_audit.py"
```

All numeric tables above are generated from raw JSONL and status files. The machine-readable sources are in [`aggregates/`](../aggregates/), and raw evidence is in [`raw/`](../raw/).
