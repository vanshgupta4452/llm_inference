# GPU Smoke Test (bounded, first paid session)

1. **Record env**: `nvidia-smi`, `nvcc --version`, engine versions, git commit.
2. **Start tiny model server first** (e.g. `Qwen/Qwen2.5-0.5B-Instruct`); record exact launch command.
3. **Health check**: `curl $BASE/v1/models` and `$BASE/version`.
4. **Dry-run** (no server calls):  
   `PYTHONPATH=. python scripts/run_sweep.py --engine vllm --model <model> --smoke --dry-run --server-cmd "<exact cmd>" --output-dir results/raw`
5. **Real smoke**: same without `--dry-run`.
6. **Verify each result JSON**: `env`, `engine_info.engine_version`, `server_cmd`, `flags`, `prompt_tokens_server`, `prompt_token_mismatch_server_minus_target`, `completion_tokens_server`. `decode_itl_s_approx` is estimate, not true per-token ITL/TPOT.
7. **Check 20k case** before long sweep: confirm `prompt_tokens_server` near target.
8. **Stop server/pause instance** before scaling up.
