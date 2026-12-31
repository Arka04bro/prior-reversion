# Prior reversion | Methods audit

Checked 21 December 2026. All seven linked arXiv full texts were accessible. These are methodological readings of the indicated versions. We did not reproduce their published numbers or audit their source code.

## What constitutes a change?

* [Caldarella et al., Thinking Past the Answer, v1](https://arxiv.org/html/2606.02835v1) define sufficiency by the first partial trace from which a forced answer is correct. They include a zero-utterance condition and distinguish unnecessary computation from losing correctness. The first success depends on the grid and on the availability of a gold answer. We use a fixed token grid and keep the corresponding oracle label retrospective.
* [Zhou, Rong and Lin, Conserved Verdicts, Drifting Commitments, v1, §§4.1–4.3 and Appendix H](https://arxiv.org/html/2611.21946v1) distinguish stop-now correctness from the probability of eventual correctness. Their primary 1.5B condition uses MATH-500 levels 3–5, FP16, one 4096-token sample at temperature 0.6 and top-p 0.95. Every 512 tokens they branch with a thinking close and boxed-answer cue, using up to 48 greedy tokens. They use the first correct checkpoint through 2048 for outcome-blind resampling with four fresh continuations and unchanged remaining budget. A budget curve among survivors can fall even when matched chains improve. Their reported variance inflation of 2.6 across eight draws implies roughly (2.6−1)/7 ≈ 0.23 under a common-rate exchangeable model. I could not verify an explicit ICC estimate of 0.23 in the text. It is not a calibration for our pairs.

We reproduce the Appendix H mid-thinking cue, preserve token IDs and use the same early cutoff for the primary analysis. We change the dataset, sample counts, budgets, token grid and possible hardware precision. We never force after closure, require balanced boxes for boxed responses, exclude capped responses from correctness and also show all-checkpoint sensitivity. Fresh draws are limited to a prespecified hash-ranked subset. We do not fit hidden-state probes. Repeated answers measure elicitation variability. A successful branch need not indicate a settled internal belief.

## Why keep the natural sample intact?

* [Qi and Jiang, Prune to Probe, v1](https://arxiv.org/html/2611.11034v1) temporarily suppress selected late MLP coordinates after an answer, compare stopping to matched random interventions, then copy the candidate or resume with the original cache. Their stability criterion targets continuation behavior. We isolate branches by recomputing from the original token prefix, without activation interventions.
* [Liu et al., CALM, v1](https://arxiv.org/html/2610.25908v1) inspect agreement of trial answers at step boundaries and selectively mask tokens associated with reasoning transitions. Local agreement can still precede revision. We retain discordant probes and leave the natural decoding distribution alone.
* [Lee et al., latent spike steering, v1](https://arxiv.org/html/2601.22484v1) detect large hidden-state changes, analyze trajectory geometry and insert cues. A pivot or a repeated phrase alone does not identify which mathematical constraint is applied. Phase 1 makes no mechanistic claim.
* [Hosseini et al., Early Stopping via Confidence Dynamics, v2](https://arxiv.org/html/2604.04930v2) track intermediate confidence and accumulated instability with a threshold schedule calibrated on separate data. We keep evaluation templates disjoint from development and do not use confidence to choose checkpoints.

## Remembering versus applying

[Kruthof, Constraint Adherence, v4, §3.5](https://arxiv.org/html/2604.28031v4) elicited restatements separately from grading compliance under iterative pressure, with additional checks on judge effects. H6 should similarly score a separate post-answer recall request. A matching wrong number on its own cannot show forgetting, reinterpretation or a training-data prior.

## Model guidance

[DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) recommends temperature 0.6, no system message, a boxed result for math and an explicit thinking start. Its sampling evaluation uses top-p 0.95. We disable top-k for this model and verify a nonempty reasoning block at runtime. [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-1.7B) recommends thinking enabled, temperature 0.6, top-p 0.95, top-k 20 and min-p 0. Greedy decoding here is confined to short forced answer completions, a measurement intervention. No experimental run uses the model cards' reported results as observations.
