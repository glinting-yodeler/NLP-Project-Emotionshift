"""Run the unchanged executed experiment driver with only its model builder extended."""
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project"
if not PROJECT.exists():
    PROJECT = ROOT / "evidence" / "kaggle_executed_source"
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

spec = importlib.util.spec_from_file_location("executed_run_experiments", PROJECT / "scripts" / "run_experiments.py")
runner = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(runner)

from model import build_lstm

original_build_model = runner.build_model


def build_model(model_type, cfg, tokenizer, speaker_capacity):
    if model_type == "lstm":
        return build_lstm(cfg, speaker_capacity)
    return original_build_model(model_type, cfg, tokenizer, speaker_capacity)


runner.build_model = build_model

# The executed runner loads the checkpoint with map_location=cuda; its saved CPU
# RNG tensor is consequently moved to CUDA. Restore it to CPU at the API boundary
# so an interrupted epoch can resume without changing the training procedure.
_set_rng_state = torch.set_rng_state


def _restore_cpu_rng_state(state):
    return _set_rng_state(state.cpu())


torch.set_rng_state = _restore_cpu_rng_state

if __name__ == "__main__":
    runner.main()
