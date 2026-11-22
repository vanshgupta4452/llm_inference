# GPU Smoke Test (bounded, first paid session)

1. **Record env**: `nvidia-smi`, `nvcc --version`, `python --version`, engine versions, git commit.
2. **Install** in clean env; download model to persistent disk.
3. **Start tiny model server first** (e.g. `Qwen/Qwen2.5-0.5B-Instruct`), record exact launch command.
4. **Health check**: `curl http://127.0.0.1:8000/v1/models` and `/version`.
5. **Dry-run** (no server calls):  
   `PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model <model> --smoke --dry-run --server-cmd "<exact cmd>" --output-dir results/raw`
6. **Real smoke** (bounded): same command without `--dry-run`.
7. **Verify JSON**: `env`, `engine_info`, `flags`, `server_cmd`, local vs server prompt token counts (`prompt_token_mismatch`), `completion_tokens`/usage present. Treat `decode_itl_s_approx` as estimate.
8. **Stop server** and pause instance before longer runs.
