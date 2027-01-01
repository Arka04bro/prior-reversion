# GPU execution status

The smoke experiment was launched in Google Colab on a Tesla T4 with 15,637,086,208 bytes of device memory, Python 3.13.18, torch 2.14.1+cu130 and Transformers 4.57.3. The reference model and tokenizer both resolved to commit ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562. Inference uses FP16 without quantization.

The initial preflight produced coherent nonempty reasoning but hit its unrelated 1024-token cap before closure. The initial engineering guard was corrected to check active reasoning and record censoring. No benchmark outcomes existed at the time of this correction. Both attempts are retained separately.

The short benchmark measured 31.037368301580823 generated tokens per second and 3,577,735,680 peak allocated bytes. Multiplying its rate by the 51,072-token ceiling gives 0.45708342694583737 hours. This projection omits prefill, I/O and long-context effects.

The corrected run folder in Colab was outputs/runs/smoke-r1-02. The notebook now records completed neutral sampling, ten natural trajectories, 31 forced probes, four fresh continuations, analysis and report generation. It records creation of a 1,364,943-byte ZIP with source_used and initial_preflight_attempt. The active runtime was subsequently replaced and its raw records are currently inaccessible. See smoke_results_review.md for the verified summary and the limits on raw-log auditing.

After the engineering correction, all 44 CPU tests passed in 29.55 seconds. Notebook upload fallback was also verified separately with two passing notebook tests. The prior 40-test summary remains the audit of the original implementation.
