# Prior Reversion in Long-Chain Reasoning

> **Phase 1 research repository · results are inconclusive.** The completed GPU run was a 10-trajectory smoke test. It exposed substantial truncation and probe attrition; it did not establish or rule out prior reversion. The 50-pair pilot and extended profile have not been run.

This project tests whether a reasoning model's final wrong answer, after an independently elicited correct answer from an active reasoning prefix, matches the correct answer to a minimally changed counterfactual problem. A second question is whether that error direction aligns with a constraint preference measured separately from the main trajectories.

## At a glance

| Item | Current status |
|---|---|
| Benchmark | 100 verified problems · 50 minimal pairs · 25 templates |
| Categories | Combinatorics · probability · quantifiers · domains · boundaries |
| Exact validation | 100/100 answers passed analytic and independent enumerative checks |
| Primary model | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| GPU smoke | Colab NVIDIA T4 · FP16 · Transformers 4.57.3 · 10 trajectories |
| Smoke truncation | 5/10 trajectories (50%) |
| Valid forced probes | 7/31 (22.6%) |
| Eligible cases | 2 trajectories |
| Harmful transitions | 0 observed; denominator too small for inference |
| H1 / H2 / H3 | Inconclusive |
| H4 / H5 / H6 | Not tested |
| Local automated suite | 47 passed · Windows CPU · 192.65 s |
| Raw smoke archive | Not retained after the Colab runtime was replaced; see [audit status](outputs/smoke_results_review.md) |

### Recorded smoke results

| Metric | Result | Interpretation |
|---|---:|---|
| Natural trajectories | 10 | Five problems per minimal-pair arm |
| Completed valid finals | 5/10 | The other five were capped/censored |
| Valid forced prefix probes | 7/31 | Invalid probes remain unresolved |
| Eligible correct-prefix cases | 2 | Insufficient denominator |
| Harmful changes | 0 | No evidence of absence at this sample size |
| Beneficial corrections | 0 | — |
| Counterfactual matches | 0 | CMR is **undefined** at 0/0 |
| CFR | 0/2 | Exploratory only; uncertainty is large |
| Neutral responses flagged for review | 7/10 | Review flag is not identical to extraction failure |
| Fresh continuations | 2/4 scored, both correct | Too few to validate the operator |
| Matched control comparisons | 0 | No control effect is estimable |

The recorded short-run throughput was 31.04 tokens/s on the T4. This is not a sustained long-context rate. Raw records are required to diagnose invalid probes; the aggregate notebook output cannot distinguish short probe budgets, forced-cue effects, and extraction failures.

## Repository contents

| Path | Purpose |
|---|---|
| [`notebooks/00_quickstart_colab.ipynb`](notebooks/00_quickstart_colab.ipynb) | Fresh-runtime, free-GPU smoke workflow |
| [`notebooks/01_pilot_experiment.ipynb`](notebooks/01_pilot_experiment.ipynb) | Persistent 50-pair pilot workflow |
| [`configs/`](configs/) | Frozen smoke, recheck, pilot, and opt-in full profiles |
| [`data/generated/`](data/generated/) | 100 problems, CSV/JSONL, preview, and validation record |
| [`src/`](src/) | Dataset, inference, extraction, statistics, storage, and report code |
| [`experiments/`](experiments/) | Staged CLI entry points, failure audit, packaging, CPU audit |
| [`tests/`](tests/) | Automated unit and end-to-end fixture tests |
| [`docs/methodology.md`](docs/methodology.md) | Estimands, denominators, exclusions, and limits |
| [`docs/related_work.md`](docs/related_work.md) | Methodology review of seven related papers |
| [`paper/manuscript.md`](paper/manuscript.md) | English feasibility manuscript draft; not a confirmatory paper |
| [`outputs/phase1_report.md`](outputs/phase1_report.md) | Report of the recorded GPU smoke run |
| [`outputs/test_summary.md`](outputs/test_summary.md) | Latest local test result |

## Run in Google Colab

1. Open [`notebooks/00_quickstart_colab.ipynb`](notebooks/00_quickstart_colab.ipynb) in Colab and select a free GPU runtime.
2. Upload `prior-reversion.zip` when prompted. The archive has the required `prior-reversion/` top-level folder.
3. Set persistent storage before a model run. The pilot notebook mounts Drive and writes per-observation checkpoints there when `PERSIST = True`.
4. Review the pinned model revision, detected GPU, precision, and preflight report before sampling.
5. Export and verify the results archive before ending the runtime. Keep one writer per run directory.

The pilot notebook has an explicit launch guard. The `full` profile is extended and is not launched by either notebook. No paid API or compute purchase is needed or included. Local target-model inference requires CUDA; this repository does not silently fall back to CPU or reduce requested sample counts.

## Experimental profiles

| Profile | Pairs | Neutral samples per pair | Trajectories per problem | New-token cap | Status |
|---|---:|---:|---:|---:|---|
| Smoke | 5 | 2 | 1 | 2,048 | **Run**; high attrition |
| Smoke recheck | 5 | 2 | 1 | 4,096 | **Not run**; engineering calibration |
| Pilot | 50 | 8 | 4 | 8,192 | **Not run** |
| Full | 50 | 32 | 8 | 16,384 | **Not run**; opt-in extended run |

`pilot.yaml` and `full.yaml` retain the planned statistical settings of 10,000 pair-cluster bootstrap repetitions and 10,000 permutations. Smoke settings use fewer repetitions for rapid pipeline checks. New model, data, budget, or operator choices require a distinct run name and configuration; runs must not be pooled across protocol changes.

## Reproducibility and data handling

Every observation is written atomically with source/configuration fingerprints and record checksums. Resume requires the same run identity and environment. Colab's `/content` directory is temporary. Set `PERSIST = True` to save to the researcher's Google Drive, and export a ZIP copy after the run. The smoke run used `PERSIST = False`; its ZIP disappeared when Colab replaced that runtime. Do not infer missing raw responses from the summary tables.

The full audit script is read-only and preserves recorded outcomes:

```powershell
python experiments/audit_failures.py PATH_TO_smoke-r1-02-results.zip --out outputs/failure_audit
```

Run local tests with:

```powershell
python -m pip install -e ".[test,gpu]"
python -m pytest -q
```

The latest local CPU suite passed 47 tests. It tests code paths, notebook structure, benchmark validation, and synthetic report generation. It is not target-model inference or GPU validation. Optional vLLM and NF4 backends remain unverified.

## Hypotheses and interpretation

| Hypothesis | Question | Recorded status |
|---|---|---|
| H1 · Counterfactual convergence | Are harmful final errors more often the exact counterfactual answer than matched controls? | Inconclusive |
| H2 · Preference alignment | Do harmful changes favor an independently measured constraint preference? | Inconclusive |
| H3 · Preference strength | Does measured preference magnitude predict convergence? | Inconclusive; insufficient events |
| H4 · Cross-model reversal | Do models with reversed preferences make directionally reversed errors? | Not tested |
| H5 · Context intervention | Does randomized priming change the error distribution? | Not tested |
| H6 · Recall versus application | Can a model recall a constraint it failed to apply? | Not tested |

A forced-answer probe is an elicited response under an intervention, not direct access to an internal belief. A counterfactual match alone is not proof of prior reversion. See the [Phase 1 smoke report](outputs/phase1_report.md) and [audit plan](docs/smoke_audit_plan.md) before interpreting results.

## Related work

The experimental design draws on work about harmful overthinking, stop-now correctness, causal decision-stability probes, decoding-time consistency, latent reasoning changes, constraint adherence, and confidence-based stopping. See [`docs/related_work.md`](docs/related_work.md) for the full-text methodology review and explicit protocol deviations.

## License and attribution

The current [`LICENSE`](LICENSE) reserves rights. Public visibility on GitHub does not grant reuse rights. Third-party model weights, libraries, and papers retain their own terms. Confirm ownership, contributor attribution, and the intended license before accepting external contributions or reusing this research code and benchmark.
