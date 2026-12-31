# Phase 1 protocol

## Dataset and independent arms

Generate 50 pairs with 25 templates and two parameter settings per template. Three templates per category are development and two held out. Both settings of a template share its split. A/B directions alternate within a template, with the initial direction selected by the dataset seed. Five development pairs form the smoke subset. Each pair changes one rendered phrase, has distinct rational answers and passes an analytic solver plus bounded enumeration. The exact numerical distance, unit-gap flag and difficulty level are fixed before model inference.

Neutral prompts remove the target phrase. Some resulting wording has a conventional interpretation or admits more than the two considered readings. Report ambiguity explicitly and inspect flagged responses. Larger configurations use grammatical rewrites of the question clause. Preferences are problem-specific elicitation frequencies conditional on A/B classification, with Wilson intervals and Jeffreys-smoothed log odds. The inference code receives neutral text without a choice list. A scored answer matching A/B is sufficient for a tentative label. Conflicting evidence abstains, and answer-only labels are flagged. No manual reassignment happens automatically. Preserve raw output and report any adjudication as a separate analysis.

Freeze neutral observations before specified problem trajectories. Arms use distinct deterministic seed ranges. Held-out results are exploratory during Phase 1. Treat a subsequently revised benchmark as a new protocol.

## Generation and probes

The reference models use their official pinned chat templates, a user-only math prompt, thinking enabled, temperature 0.6 and top-p 0.95. Top-k is zero for R1 and 20 for Qwen3. A preflight problem unrelated to the benchmark verifies a nonempty active reasoning span and records whether closure was observed. Model loading requires CUDA. Each completed observation records prompt text, prompt IDs, template, completion IDs, boundaries, extraction status, seed, sampling parameters, versions, wall time and device memory.

Checkpoints count generated tokens at 256, 512, 1024, 2048, 4096, 8192, 12288 and 16384. Only active reasoning prefixes qualify. Each greedy probe recomputes a separate token prefix and appends the Appendix H cue from Zhou et al. The completion cap is 48 tokens. Unlike their permissive brace rule, boxes must close here. Repeated sampled probes use the same prefix but independent seeds. Pairwise agreement and full agreement with the deterministic probe are separate diagnostics. Unstable results remain visible. All-correct repeated-probe cases form a sensitivity cohort.

Fresh continuations use the earliest correct forced checkpoint through 2048. Rank eligible trajectory/checkpoint keys with a fixed seed, take the configured subset and sample four fresh natural continuations with the original remaining token budget. Natural final correctness never enters selection. Branches do not reuse mutated caches.

### Preflight engineering correction

The first T4 attempt produced coherent, nonempty reasoning on the unrelated preflight arithmetic question but reached its 1024-token cap before closing. Requiring a complete answer prevented the experiment for a condition unrelated to checking active reasoning. The corrected preflight accepts either an open or closed nonempty thinking span and records its state and truncation. Main neutral and trajectory budgets remain unchanged. The initial attempt is retained separately and no benchmark observations from it are pooled into the corrected run. An open capped preflight supplies no final-answer correctness evidence.

## Outcomes and denominators

Valid finals require EOS completion, a valid reasoning delimiter, unambiguous final extraction and exact scoring. Capped outputs are censored even if they contain a plausible answer. A generation reaching the cap on EOS counts as completed. Extraction accepts a consistent set of balanced final boxes or a standalone final arithmetic answer. It never searches the reasoning for a correct numeral. Symbolic scoring uses a bounded arithmetic AST with exact rational evaluation. Unsupported answers remain unresolved.

The four-way trajectory matrix uses the first valid early probe and the natural final. A second non-overlapping trajectory classification asks whether any valid correct probe occurs through 2048 and whether the final answer is wrong. This permits a W→W first-probe matrix entry alongside later harmful change. Prefix-to-final counts are descriptive and never used as independent trajectory observations. Beneficial correction means any early wrong probe followed by a correct final.

* Conditional harmful rate divides harmful trajectories by trajectories with a correct early probe and valid final.
* Unconditional observed harm divides harmful trajectories by all attempted natural trajectories.
* CMR divides counterfactual matches by valid harmful trajectories.
* CFR divides counterfactual matches by eligible correct-prefix trajectories.
* Ordinary errors require at least one attempted probe, every attempted probe valid, no correct probe anywhere on the available grid and a valid wrong final.

The accuracy curve describes stop-now correctness among currently active and valid probes. Cohort membership changes across budgets. The earliest-grid and length-stratified sensitivities help expose selection. This release does not claim that the curve isolates causal effects of extra reasoning. Missing-outcome bounds pessimistically assign unresolved finals or potentially hidden early correctness to either extreme.

## Controls

Shuffled answers use randomized minimum-cost one-to-one assignment within category, split and answer type. Exclude the same pair, original correct value and original counterfactual value. Dummy donors allow unmatched rows. Assignment prioritizes difficulty and then log magnitude and distance. This deliberately conditions the null on incorrect alternatives and must be described when reporting.

Numerical alternatives reflect the counterfactual value across the correct value, preserving absolute distance exactly. Negative counts, invalid probability values and incompatible answer types are unavailable. Frequency controls use only ordinary errors from other pairs in the same category and split. Require exactly equal empirical frequency to the focal counterfactual, match answer type and choose the nearest magnitude/distance candidate with deterministic tie-breaking. An empty histogram or missing candidate leaves the control unavailable.

Ordinary controls use the same problem's independently seeded never-correct trajectories and compare their counterfactual frequency with harmful trajectories. Report the donor count and hit count for every problem. This comparison conditions on the availability of an ordinary error and can select a nonrepresentative subset. All contrasts report their own denominators. A baseline cannot substitute for a missing comparator.

## Statistical interpretation

Resample whole minimal pairs by default, retaining both directions and all rollouts. Template clustering is configurable and should be an additional sensitivity. Final profiles use 10000 bootstrap draws and sign permutations. Smoke uses 300. For control contrasts, flip all signed contributions within a pair together. The exchangeability assumption is exploratory because model errors and numerically selected controls are not randomized assignments. H2 compares CFR within pairs that have eligible observations in both directions. Pooling the two direction groups can change composition and is descriptive only.

Sparse binary metrics suppress degenerate bootstrap intervals at all-zero/all-one counts and always expose raw counts. Wilson intervals are supplied only as an IID reference. Fewer than ten clusters, fewer than five event clusters or fewer than five events/non-events yields insufficient evidence. A permutation p-value additionally requires eight informative pairs. Own-data ICC uses an unequal-size one-way moment estimate and may be negative or undefined. The paper's variance inflation is used only as a design reference.

Exploratory logistic regression predicts counterfactual failure among eligible cases using preference for the alternate constraint and log reasoning length. It requires 20 clusters, at least 30 events and non-events and ten event clusters, a full-rank design, convergence and a conditioned Hessian. Cluster sandwich intervals are approximate. It omits category and difficulty effects because a 50-pair rare-event sample may not support them. Residual confounding remains. A Jeffreys draw shared across each pair provides a preference-only slope sensitivity over 200 refits. This range is separate from the sampling interval. Directional uncertainty also draws one preference per pair. Neither range is a complete joint confidence interval.

Other sensitivities exclude unit gaps, require stable repeated probes, require four classified neutral responses, compare early cutoff 512, separate template splits and stratify short/long reasoning. No unavailable subset is silently merged into a larger cohort. The report conservatively keeps hypotheses inconclusive until a researcher reviews controls and sensitivity results. Positive exploratory p-values cannot automatically certify support.

`src.statistics.power_analysis.simulate` implements a beta-binomial design simulation with variable eligibility. It accepts the candidate pair count, draws, risks and ICC. Its paired approximation is a planning tool with user-supplied effect assumptions, and writes no empirical findings. Estimate event rates and dependence from the smoke/pilot before powering a replication. Do not use ICC 0.23 as the measured clustering of this benchmark.

## Scope and execution limits

H4–H6 have pure helper functions for cross-model reversal, randomized priming arms and recall prompts. They have no automatic inference workflow or mitigation algorithm. Actual Colab execution, optional vLLM, NF4, Drive recovery across machines and target-model thinking behavior require GPU validation. The CPU suite exercises formula correctness, generation call compatibility, synthetic pipeline recovery and all graphics in temporary test storage. The report identifies experiments without collected observations as NOT RUN.
