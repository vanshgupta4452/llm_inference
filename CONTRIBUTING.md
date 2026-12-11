# Contributing

Thanks for helping make these benchmarks easier to reproduce and interpret.

## Before opening a pull request

- Keep changes focused and explain the motivation and expected behavior.
- Preserve existing measurements in `results/raw/`; put new runs in a new session directory.
- Distinguish measured results from estimates and projections.
- Benchmark scripts must accept `--model` and `--output-dir`, write JSON, and capture hardware, software, and server settings.
- Do not start long GPU runs without maintainer approval. Prefer dry runs and small models for workflow checks.
- Do not commit credentials, private data, PID files, or machine-specific logs.
- Include a reproduction command and describe the validation performed.

## Development

The calculator can be used without a GPU. Install `requirements.txt` and follow the CPU-only commands in the README. GPU benchmarks require a compatible driver, CUDA/PyTorch build, and serving engine; record the exact versions used.
