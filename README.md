# DASE7506 MP3 export — SQL repair agent (no live LLM)

Official test score: **193 / 240 = 80.42 %** (`outputs/test-score.json`, unchanged scorer output).

* `submission/submission.py` — entry point, `create_agent(checkpoint=None)`
* `submission/repair_agent/` — controller, candidate generation, alignment, schema repair, value linking, features
* `submission/config.json` — learned weights (fitted on the train split only) and switches
* `submission/report.md` / `report.pdf` — report (loop, ablations, cost, failures, prompt-injection, provenance)
* `outputs/` — `test.json`, `test-score.json`, `validation.json`, `validation-score.json`, `ablations/`
* `analysis/` — offline training / analysis scripts (train + validation only), see `requirements-dev.txt`

## Reproduce (Linux, Python 3.11/3.12, offline)

```bash
# at the root of the unchanged official course package, with this export's submission/ copied there
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt     # sqlglot==27.29.0
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict --split test \
  --method submission/submission.py --checkpoint submission/config.json --output outputs/test.json
python -m mp3_sql.score --split test --predictions outputs/test.json --output outputs/test-score.json
```

Validation: same commands with `--split validation` (99 / 120). Measured: 64 s wall for test prediction +
scoring with 4 CPUs and a 2 GiB address-space limit, peak RSS 126 MB. No model, GPU or network needed.
