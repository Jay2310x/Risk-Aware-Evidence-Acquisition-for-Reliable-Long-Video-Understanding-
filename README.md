# Risk-Aware Evidence Acquisition for Long-Video Understanding

M.Tech dissertation project (COEP Tech, Pune). A controller wraps a pretrained VideoLLM: it
answers from a few frames, estimates the risk that the answer is wrong, and then **stops**,
**acquires more temporal evidence**, or **abstains**, under an explicit compute budget.

## Layout
```
configs/      experiment configs (a run = git commit + config)
examples/     tiny example manifest (format reference)
scripts/      entry points (run_baseline.py, ...)
src/riskvid/
  data/       manifest loading, video decoding
  sampling/   frame/segment selection (uniform now; risk-based later)
  models/     VideoLLM wrappers behind one interface (+ dummy for tests)
  risk/       risk signals and fusion/calibration
  controller/ budget, escalation ladder, (later) utility-based selector
  eval/       accuracy, ECE, risk-coverage, AURC
tests/        unit tests
docs/         design notes and decisions
```
`data/`, `cache/`, `outputs/` are git-ignored. Never commit videos, frames, or weights.

## Setup
```bash
pip install -r requirements.txt
pip install -e .
pytest                     # unit tests, no GPU needed
```

## Quick check (no GPU, no videos)
```bash
python scripts/run_baseline.py --config configs/baseline.yaml --dry-run
```

## Manifest format (JSONL, one question per line)
`video_id, video_path, duration, question, options[], answer (letter), meta{}`
Split calibration/test **by video** (`split_by_video`) to avoid leakage.

## Roadmap
- [x] Step 0: repo skeleton, logger, config, tests
- [ ] Step 1: real data pipeline (Video-MME-v2 dev subset manifest, frame cache)
- [ ] Step 2: Qwen2.5-VL wrapper (option-letter logits, one forward pass)
- [ ] Step 3: uniform baselines K = 8/16/32/64 (accuracy vs cost)
- [ ] Step 4: cost accounting (frames, visual tokens, latency)
- [ ] Step 5: risk-signal study (AUROC, fusion, calibration, AURC)
- [ ] Step 6: escalation-ladder controller
- [ ] Step 7: temporal selector + utility (ΔReliability - λ·Cost)
- [ ] Step 8: abstention + ablations

## Reproducibility
Every run writes a JSONL log whose header holds the git commit hash and the full config.
