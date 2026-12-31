# Smoke audit and engineering calibration

The saved Colab notebook confirms five capped natural trajectories out of ten, seven valid forced probes out of 31, two eligible trajectories, seven review flags among ten neutral samples and two valid fresh continuations among four attempts. There were zero observed harmful changes, beneficial corrections and counterfactual matches. CMR is undefined because its denominator is zero. These observations leave H1–H3 inconclusive.

The original runtime was replaced before raw files could be retrieved in this chat. A filesystem check in the new runtime returned only .config and sample_data. The old result ZIP and old run directory were both absent. The notebook shows successful creation of /content/smoke-r1-02-results.zip with 1,364,943 bytes. Raw-log causes are currently unverified. The initial run used PERSIST=False. Its recorded summary is available, but it cannot substitute for the raw samples needed to audit extraction.

## Audit the exported records

```powershell
python experiments/audit_failures.py PATH_TO_smoke-r1-02-results.zip --out outputs/failure_audit
```

The audit verifies record checksums and inspects all failed probes and neutral review cases without consulting gold correctness or changing observed labels. It reports stop reasons, closed/unclosed boxes, duplicate boxed cues, extra thinking delimiters and whether a capped probe would parse if censoring were ignored. That last diagnostic is not permission to count a truncated natural response as complete.

The generation implementation currently applies EOS/cap completion rules to probe branches as well as natural responses. It also prepends an open boxed cue when constructing the final probe string. These are concrete code paths to inspect. The existing data do not yet establish whether either explains the 24 failed probes.

Review flags cover several conditions. An exact answer classified as A or B without the exact constraint phrase also receives review=True. A high review fraction therefore does not identify the fraction of unclassifiable preferences. Audit label counts, completion status and textual evidence separately. Never force genuinely ambiguous answers into A/B to lower the review percentage.

## Prepared configuration

configs/smoke_recheck.yaml is a proposed engineering calibration, currently NOT RUN. It pins the observed model revision and FP16, keeps the same five development pairs and seeds, raises natural and neutral caps to 4096 and probe completions to 128. Strict preflight requires an observed closing delimiter within a separate 4096-token diagnostic budget. The early-correct cutoff stays 2048. Reusing seeds makes it a paired engineering comparison, not an independent confirmation.

Do not launch the pilot before inspecting the raw audit and choosing the final probe operator. If longer probes are retained, document that deviation from the 48-token reference. Test a balanced-box stopping rule only as a distinct operator, with its own stop reason and calibration. The parser remains unchanged pending raw evidence.

The proposed quality targets of natural truncation below 15–20% and probe validity above 80% are descriptive engineering goals. Five pairs cannot certify those population rates or establish power for rare harmful events. Report binomial uncertainty, per-problem losses and the full neutral label distribution. A low ambiguous-response rate is not an optimization objective.

For the next GPU run use a new folder and persistent storage or immediately verify the downloaded archive before the runtime is released. No new target-model inference has been launched by the audit preparation.
