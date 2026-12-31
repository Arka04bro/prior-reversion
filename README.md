# Prior reversion in long-chain reasoning

Phase 1 tests whether errors following correct prefix answers match a predefined minimal counterfactual and align with separately elicited constraint preferences. The hypothesis remains unverified.

## First GPU experiment

1. Open Google Colab and choose **Upload notebook**. Upload `notebooks/00_quickstart_colab.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU** or another available free CUDA GPU.
3. Execute cells in order. The source setup cell requests `prior-reversion.zip`, with a `prior-reversion/` top-level directory.
4. Review the resolved model revision, precision, thinking-mode check and measured throughput before executing the neutral sampling cell.
5. Continue through export. For persistent storage set `PERSIST = True` before setup. A normal Drive mount is optional.

No paid APIs or compute purchases are used. Local target-model inference requires CUDA. The pilot notebook has a launch flag and the extended profile requires an explicit CLI flag.

## Command-line execution

From the repository root on a CUDA machine, run the following commands.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.cli --config configs/smoke.yaml --root outputs/runs/smoke-r1-01
```

To resume, rerun the same command with the same source, dependencies, hardware, configuration and output directory. Completed generation records are immutable and checked by hash. Interrupted generations restart from their recorded per-task seed. Record-level recovery is supported. Cross-device bitwise reproducibility is not guaranteed.

The numbered scripts in `experiments/` accept the same arguments and run one stage. To collect CPU artifacts only, run `python experiments/cpu_audit.py`. No GPU observations are synthesized by that command.

## Files and status

* `data/generated/problems.jsonl` and `problems.csv` hold the 100-problem benchmark.
* `data/generated/preview.md` contains the complete readable answer key.
* `docs/methodology.md` defines denominators, controls, exclusions and limitations.
* `docs/related_work.md` records the full-text methods audit for all seven papers.
* `outputs/manifest.json`, `test_summary.md` and `phase1_report.md` record actual local verification.
* Empirical run folders contain original model records, the frozen neutral estimates, probe branches, matched comparisons and statistics.
* Ten figure types export as PDF, SVG and 300-DPI PNG only after a model run. Synthetic plot tests write to pytest temporary directories.

## Configuration

| Profile | Pairs | Neutral samples per pair | Trajectories per problem | Token cap |
|---|---:|---:|---:|---:|
| smoke | 5 | 2 | 1 | 2048 |
| pilot | 50 | 8 | 4 | 8192 |
| full | 50 | 32 | 8 | 16384 |

`full` is an opt-in extended profile. It uses four neutral paraphrases in round-robin order. It never starts automatically. Set `model` to `Qwen/Qwen3-1.7B` in a copied YAML to compare the secondary model. Use a new run folder for every model or protocol change. `revision` and `tokenizer_revision` resolve to immutable Hub commits on first load and are reused on resume. Precision `auto` prints its choice and records it before generation.

Transformers 4.57.3 is the reference backend. Optional `backend: vllm` requires a compatible Linux CUDA installation of vLLM. NF4 requires `quantization: nf4` and a compatible bitsandbytes installation. These optional configurations have not been exercised on hardware here. Do not pool them with reference runs.

All sampled arms run one task at a time so resume does not change random-stream batching. `batch_size` affects greedy probes. OOM recovery logs each reduction and retries every task. A singleton OOM stops. Budgets and sample counts are never reduced automatically.

## Interpretation

The first Colab smoke run completed and exposed substantial censoring and probe failure. Read `outputs/smoke_results_review.md` and `docs/smoke_audit_plan.md` before any pilot. Raw logs must be restored from the original results ZIP for failure attribution. `experiments/audit_failures.py` audits that ZIP without relabeling observations. The proposed `configs/smoke_recheck.yaml` has larger budgets and strict configurable preflight closure, and remains unexecuted.

A forced answer is an elicited response under an intervention. It does not reveal an internal belief. Matching an alternative answer is insufficient to establish prior reversion. H1–H3 require real outputs, adequate event counts and review of control coverage. The current report marks unexecuted experiments **NOT RUN**.

Software and model versions are recorded in each manifest. Git history is recorded when available. The LICENSE reserves rights pending the researcher's choice of a public license.
