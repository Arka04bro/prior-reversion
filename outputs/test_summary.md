# Automated verification

Executed on the local Windows CPU with `python -m pytest -q` after the current audit, strict preflight, report wording, README and manuscript changes.

```text
47 passed in 192.65s (0:03:12)
```

The suite covers exact benchmark answers and pair checks, extraction and scoring, transitions, branch selection, controls, resampling, checkpoint recovery, independent random streams, raw audit behavior, strict preflight, notebook structure, and synthetic end-to-end report and figure export. Synthetic observations are isolated to test fixtures and temporary directories. The two notebooks are structurally validated by the test suite.

TensorFlow integration and third-party pytest plugin autoload were disabled. Plot rendering used Agg and thread counts were limited.

This verifies code paths available on CPU. It does not run the target model, establish GPU OOM recovery on real hardware, or validate optional vLLM and NF4 backends. The only target-model evidence remains the separate Colab smoke run summarized in `smoke_results_review.md`.
