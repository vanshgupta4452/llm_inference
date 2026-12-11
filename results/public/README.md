# Published benchmark artifacts

These JSON files are sanitized copies of selected runs from `results/raw/`. They preserve numeric measurements, request settings, and environment metadata, and remove generated response text. The original source files are not modified by `scripts/sanitize_artifacts.py`.

To create or refresh a copy:

```bash
PYTHONPATH=. python scripts/sanitize_artifacts.py results/raw/<session>/<artifact>.json
```

By default, the script writes to the matching path under `results/public/`.
