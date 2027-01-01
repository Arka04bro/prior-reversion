# When Reasoning Changes the Answer: A Feasibility Study of Prior Reversion in Long-Chain Reasoning

**Arkat Khassanov**  
Working manuscript · 1 January 2027  
**Status: feasibility report; not a confirmatory paper**

## Abstract

Reasoning models can revise an answer after an intermediate computation. We ask whether an incorrect final answer following a correct answer elicited from an active reasoning prefix matches the correct answer to a minimally modified mathematical problem, and whether that direction is associated with a separately elicited constraint preference. We built a 100-problem benchmark comprising 50 mathematical minimal pairs across five constraint categories, with exact analytic and enumerative validation. We ran a small feasibility smoke test with DeepSeek-R1-Distill-Qwen-1.5B in FP16 on a Colab NVIDIA T4. The saved notebook reports 10 natural trajectories, of which 5 reached the token cap; 7 valid answers among 31 forced prefix probes; and 2 trajectories with an eligible correct-prefix answer. No harmful transition, beneficial correction, or counterfactual match was observed. The counterfactual match rate is undefined because there were no valid harmful transitions. Only 2 of 4 fresh continuations were scored. These results are inconclusive for all three Phase 1 hypotheses. The run establishes that the pipeline can execute on a free T4, while revealing substantial censoring and probe attrition. Raw observation files were not retained in the replacement runtime, so the notebook summary cannot be independently reanalysed. This study therefore reports feasibility and measurement failure, not evidence for or against prior reversion.

**Keywords:** reasoning models; overthinking; counterfactual evaluation; answer revision; measurement validity; feasibility study

## 1. Introduction

Long reasoning traces create an evaluation problem: a correct intermediate answer can be followed by an incorrect final answer, while a final-only score hides when the change occurred. A further question is whether the wrong answer corresponds to a specific alternative interpretation of the same problem. We call that proposed pattern *prior reversion* when the alternative interpretation is independently shown to be behaviorally preferred. This is a hypothesis about observable response patterns, not a claim that a probe exposes a model's internal belief or training distribution.

This work asks whether, after a correct answer is elicited from a prefix of an active reasoning trace, the final answer matches the answer to a predefined minimal counterfactual more often than matched controls. It also asks whether independently elicited constraint preferences predict the direction of such changes. The Phase 1 scope is H1 (counterfactual convergence), H2 (asymmetric direction toward a measured preference), and exploratory H3 (association with preference strength). H4–H6 are outside the present empirical scope.

The available run is a smoke test, not a powered test of these hypotheses. We report it because its failures directly inform measurement design. We make no confirmatory or causal claim.

## 2. Research questions and hypotheses

**H1 — Counterfactual answer convergence.** Among valid correct-to-incorrect transitions, the final answer matches the correct answer to the predefined minimally modified counterfactual more often than matched controls.

**H2 — Asymmetric preference alignment.** Correct-to-incorrect transitions toward an independently measured preferred constraint occur more often than transitions toward the non-preferred constraint.

**H3 — Preference strength.** Independently measured behavioral preference strength predicts counterfactual convergence. This is exploratory and requires sufficient independent pairs and events.

The hypotheses remain unverified. The present denominators are too small to estimate these effects.

## 3. Methods

### 3.1 Minimal-pair benchmark

The benchmark contains 50 pairs (100 fully specified problems), five categories with ten pairs each, and 25 underlying templates. Categories cover combinatorics, probability, quantifiers, domain restrictions, and boundary conditions. Templates are split into development and held-out subsets before inference. Each pair changes one rendered constraint, has distinct exact answers, and is checked by an analytic solver and an independent bounded enumerator. Ten pairs have a unit answer gap and are tracked separately. The complete generated dataset and validation record are included with the research code.

### 3.2 Model and smoke configuration

The recorded GPU run used `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, model and tokenizer revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, Transformers 4.57.3, FP16, and an NVIDIA T4. No quantization was used. Sampling used temperature 0.6, top-p 0.95, and top-k 0. The smoke subset comprised five development pairs. The run recorded ten neutral responses (two per pair) and ten natural trajectories (one per problem), each with a 2,048-new-token cap. Forced probes used a greedy 48-token cap and predefined checkpoints. The primary early-correct cutoff was 2,048 tokens. Four fresh continuations were attempted on a selected subset.

Neutral preference responses and specified-problem trajectories were generated as separate arms with independent seeds. The preference elicitation allowed A, B, ambiguous, both, other, and extraction failure labels; uncertain cases were flagged rather than automatically forced into A/B. A review flag can indicate missing exact textual evidence even where an A/B answer was extracted, so review is not synonymous with extraction failure.

### 3.3 Outcomes and censoring

Prefix probes branch from exact natural token prefixes and do not modify the original trajectory. Natural finals count as valid only when the generation completes and its answer can be extracted unambiguously and scored exactly. Capped generations are treated as censored, not as completed wrong answers. A harmful transition requires a valid correct prefix answer followed by a valid incorrect natural final. The counterfactual match rate (CMR) uses valid harmful transitions as its denominator; it is undefined when that denominator is zero. The counterfactual failure risk (CFR) uses eligible correct-prefix cases as its denominator.

### 3.4 Statistical plan

The repository implements pair-clustered resampling and permutation procedures, proportion intervals, matched controls, exploratory regression, power simulation, and selection sensitivity analyses. Those procedures do not turn an empty or tiny event set into an estimable effect. We report counts and explicitly mark unavailable contrasts. The saved smoke summary gives a pair-bootstrap interval of [0.2, 0.8] for the truncation fraction and conservative harm bounds of [0.0, 0.5]. No control contrast, permutation p-value, or stable preference regression was estimable in this run.

## 4. Results

### 4.1 Engineering feasibility

The benchmark's 100 answers passed the analytic and enumerative checks. The saved Colab notebook reports short-run throughput of 31.04 tokens/s and peak allocated memory of 3,577,735,680 bytes. These are measurements from a short benchmark, not a guarantee of sustained long-context throughput. The model loaded and the smoke pipeline completed through report and export stages.

### 4.2 Measurement attrition and outcomes

| Measure | Recorded result |
|---|---:|
| Natural trajectories | 10 |
| Completed trajectories with valid final answers | 5 |
| Natural trajectories capped | 5/10 (50%) |
| Valid forced probes | 7/31 (22.6%) |
| Eligible correct-prefix trajectories | 2 |
| Harmful transitions | 0 |
| Beneficial corrections | 0 |
| Counterfactual matches | 0 |
| CMR | 0/0; undefined |
| CFR | 0/2 |
| Neutral responses flagged for review | 7/10 |
| Valid fresh continuations | 2/4 |
| Correct among scored fresh continuations | 2/2 |
| Matched-control comparisons available | 0 |

The notebook reports H1, H2, and H3 as **Inconclusive** and H4–H6 as **Not tested**. Zero observed events in two eligible trajectories is not evidence that the event rate is zero. The 50% censoring rate and low probe yield prevent useful estimation of the target phenomenon. The two scored fresh continuations are too few to validate the probe operator.

### 4.3 Raw-data availability

The completed notebook records creation of `smoke-r1-02-results.zip` (1,364,943 bytes), but the run used non-persistent Colab storage. After the runtime was replaced, the archive and run directory were absent from the active session. The notebook summary was inspected, but raw generation records were not available for local checksum verification or failure attribution. We therefore report the counts as recorded in the saved notebook and do not claim independent raw-data reanalysis. No raw text examples are reproduced here.

## 5. Discussion

This smoke test demonstrates that the code can load the target model on a free T4, validate the benchmark, generate and score some responses, and produce a report. It also shows that the current measurement configuration loses too much data for the intended inference. Half the natural generations were capped, fewer than one quarter of forced probes were valid, and only two trajectories entered the eligible denominator. The neutral review rate also requires a label-by-label audit; it cannot be interpreted as a 70% extraction failure rate.

Several explanations remain open. Longer natural reasoning budgets may reduce censoring. The forced probe may fail because its completion budget is too short, because of the forced reasoning terminator and answer cue, or because answer extraction is overly strict. These alternatives cannot be distinguished from the saved summary alone. It would be unsound to change the parser or probe operator after seeing aggregate failures and then treat the same run as confirmatory.

The observed zero harmful transitions neither supports nor refutes prior reversion. CMR is undefined, all matched control comparisons are unavailable, and H3 is not estimable. The two correct scored fresh continuations are descriptive only. No claim about mechanism, internal preference, causal influence, or generalization to other models is warranted.

## 6. Limitations

1. The smoke test used five pairs and ten trajectories, far below the planned pilot and extended configurations.
2. Half the natural traces were censored at 2,048 tokens; forced-probe validity was 22.6%.
3. Only two cases were eligible for a correct-prefix transition analysis, with no harmful events.
4. There were no available matched-control comparisons and no estimable preference-strength regression.
5. Raw outputs were not retained after the Colab runtime replacement, preventing independent reanalysis and diagnostic attribution.
6. Seven neutral review flags have not been decomposed by label and reason. They are not equivalent to seven extraction failures.
7. Behavioral preference elicitation is an observable response tendency under a prompt, not a direct measurement of an internal or training-data prior.
8. The model, benchmark domain, and single-GPU environment constrain external validity.

## 7. Conclusion and next experiment

The current evidence supports a feasibility conclusion only: the pipeline ran on a free T4, but the smoke configuration did not measure enough valid outcomes to test H1–H3. The paper should not be presented as a positive empirical result or a completed confirmatory test.

The next step is to restore the original result archive and audit every invalid probe and reviewed neutral response without relabeling outcomes. Then freeze a probe operator and run a separately named, persistent engineering calibration with longer generation budgets and strict preflight closure. If attrition becomes acceptably low, the full 50-pair pilot should be run with the prespecified seeds and analysis plan, followed by a held-out confirmation. A revised operator or protocol requires a new run identity and must not be pooled with the original smoke. Only then can the team decide whether a hypothesis-testing paper is warranted.

## Reproducibility statement

The executable repository, exact benchmark, configs, test suite, Colab notebooks, methodology notes, and recorded smoke summary accompany this manuscript. The `smoke_recheck` and `pilot` profiles are **NOT RUN**. The extended `full` profile is **NOT RUN**. The raw archive from the completed Colab run is currently unavailable. A fresh execution requires a CUDA runtime and should use persistent storage. No paid API or compute service was used.

## References

1. Caldarella et al. *Thinking Past the Answer: Evaluating Harmful Overthinking in Large Reasoning Models*. arXiv:2606.02835, v1. https://arxiv.org/abs/2606.02835
2. Zhou, Rong, and Lin. *Conserved Verdicts, Drifting Commitments: Identifying Harmful Overthinking*. arXiv:2611.21946, v1. https://arxiv.org/abs/2611.21946
3. Qi and Jiang. *Prune to Probe: Causal Decision-Stability Probes for Efficient Reasoning*. arXiv:2611.11034, v1. https://arxiv.org/abs/2611.11034
4. Liu et al. *CALM: Consistency-Aware Logit Masking in Decoding Space for Mitigating Overthinking*. arXiv:2610.25908, v1. https://arxiv.org/abs/2610.25908
5. *Mitigating Cognitive Inertia in Large Reasoning Models via Latent Spike Steering*. arXiv:2601.22484, v1. https://arxiv.org/abs/2601.22484
6. Kruthof. *Constraint Adherence in Multi-Turn LLM Ideation*. arXiv:2604.28031, v4. https://arxiv.org/abs/2604.28031
7. *Early Stopping for Large Reasoning Models via Confidence Dynamics*. arXiv:2604.04930, v2. https://arxiv.org/abs/2604.04930
8. DeepSeek-AI. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

The related-work review documents which full texts were inspected and the methodological details used here. Published results from these works are not treated as observations in this experiment.
