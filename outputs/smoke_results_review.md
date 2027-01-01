# Phase 1 smoke results and audit status

The research question is whether an incorrect final answer following a correct forced prefix answer matches the other member of a mathematical minimal pair, and whether independently elicited preferences predict its direction.

The Google Colab notebook at https://colab.research.google.com/drive/1CUlszZanIV4tWs3nA0nRPiabm1hmEI3r records a completed T4 run. Its saved outputs were inspected directly. The following counts come from that notebook. Raw generation files are currently unavailable in the active runtime and have not been audited locally.

## Verified recorded setup

DeepSeek-R1-Distill-Qwen-1.5B and tokenizer revision ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562, FP16, Transformers 4.57.3, no quantization. Temperature 0.6, top-p 0.95 and top-k zero. Five development pairs, ten neutral samples, ten natural trajectories capped at 2048 new tokens, greedy forced probes capped at 48. The early-correct cutoff was 2048.

All 100 benchmark answers passed analytic and enumerative checks. The benchmark has 50 pairs, 25 templates and ten unit-gap pairs. The short generation benchmark measured 31.037368301580823 tokens per second and 3,577,735,680 peak allocated bytes. The 74,776,576-byte KV estimate is a planning calculation, not an additional measured allocation to add mechanically to peak memory.

## Recorded results

| Measurement | Observed value |
|---|---:|
| Natural trajectories generated | 10 |
| Completed and valid natural finals | 5 |
| Capped natural trajectories | 5/10 |
| Valid forced probes | 7/31 |
| Eligible correct-prefix trajectories | 2 |
| Harmful transitions | 0 |
| Beneficial corrections | 0 |
| Counterfactual matches | 0 |
| CMR | 0/0, undefined |
| CFR | 0/2 |
| Neutral review flags | 7/10 |
| Valid fresh continuations | 2/4 |
| Correct scored fresh continuations | 2/2 |
| Available matched control comparisons | 0 |

The notebook reports a pair-bootstrap interval [0.2, 0.8] for truncation and conservative harm bounds [0.0, 0.5]. With five pairs, two eligible trajectories and zero observed events, these observations cannot determine rare-event risk or power. No control effect, permutation p-value or stable H3 regression is estimable.

H1, H2 and H3 are **Inconclusive**. H4–H6 are **Not tested**. The run demonstrates executable infrastructure and exposes measurement loss. It supplies no preliminary evidence supporting prior reversion. It also cannot rule it out.

## What failed and what remains unresolved

The first unrelated preflight reasoning response reached a 1024-token cap. The initial strict guard was changed to accept a nonempty active reasoning span and record its censoring. No benchmark observations existed before that correction. The corrected experiment was saved separately.

After the completed run, the runtime was replaced. A new-session check found only .config and sample_data in /content. Both the original run directory and its result ZIP were absent. The notebook records creation of smoke-r1-02-results.zip with 1,364,943 bytes. The first run used PERSIST=False. This loss of access prevents attribution of failed probes to token budget, formatting or extraction. A downloaded copy of the ZIP would restore the raw evidence.

Review=True is not identical to extraction_failure. Some A/B labels receive that flag because the exact constraint wording was absent. The seven flags must be separated by label, completion and textual-evidence status before judging H2/H3 feasibility. Their breakdown has not been verified from raw files.

## Prepared follow-up

The read-only failure audit checks record hashes and reports every failed probe and reviewed neutral response, including exact generated text and stop status. Its alternate uncapped parse is diagnostic only and never changes original labels.

smoke_recheck.yaml is prepared but **NOT RUN**. It pins the observed revision and FP16, raises natural and neutral caps to 4096, uses 128-token probes and requires closure in a configurable 4096-token preflight. It reuses the same five development pairs and seeds for engineering comparison. This is not an independent replication. Parser behavior is unchanged pending the original raw audit.

Do not start the pilot yet. Audit the original ZIP, freeze the measurement operator, run the separate calibration with verified persistence and then evaluate censoring and probe validity. Numerical matches could still arise from arithmetic mistakes, conventional interpretations and selection among longer surviving traces. Poor extraction or open reasoning alone does not establish model preference reversion.
