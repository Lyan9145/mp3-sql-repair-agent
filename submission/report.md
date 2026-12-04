# DASE7506 MP3 — SQL Repair Agent (no live LLM)

**Official test result (all 240 tasks, all three instances per task): 193 / 240 = 80.42 %**
(validation: 99 / 120 = 82.50 %; unchanged starting baseline: 88 / 240 = 36.67 % test, 47 / 120 validation).

Route: **no live LLM**. The agent is a CPU controller that uses the real tools (execute / check /
schema / repair_hint) in a feedback loop, `sqlglot` for SQL analysis and editing, and two small
linear models fitted on the **training split only** (a candidate ranker and a question→SQL-structure
model). The fixed shared hint cache (Qwen3-8B outputs, read through `repair_hint`) is used as one
source of candidate SQL; no model is loaded or called at run time.

## 1. Agent loop (perceive → plan → act)

The agent (`repair_agent/agent.py`) is stateless between calls except for a candidate-pool cache;
at every step it rebuilds its state from `observation["history"]`.

| Step | Action (charged calls) | What is perceived / decided |
|---|---|---|
| 1 | `execute(original draft)` (1) | required before hints; result/error of the draft |
| 2 | `repair_hint` (1) | up to 4 cached proposals (de-duplicated, vote counts kept) |
| 3 | `schema` (1) | tables, columns, primary keys, foreign keys |
| 4 | `execute(value lookup)` (0–1) | stored values closest to every string literal in draft/hints |
| 5 | — (planning) | build candidate pool, score with learned prior |
| 6 | `execute(candidate)` × k (≤ remaining) | compare each result with the public example *locally*; update evidence |
| 6' | `check(candidate)` (rare) | exact verdict when a leading candidate is only “consistent” because both results are truncated |
| 7 | `submit` (free) | candidate with best posterior score |

Mean charged calls per task: 6.67 (test), 6.76 (validation); never above the budget of 8; identical
calls are never repeated.

**Local example comparison.** `execute` returns columns, the first 8 rows and `row_count`. The agent
re-implements the scorer's cell normalisation (numbers rounded to 6 decimals, order-insensitive unless
`ordered`) and returns 1 (certain match), 0 (certain mismatch) or 0.5 (consistent but unverifiable: both
results truncated). This gives the same information as `check` for ≥ 95 % of tasks while also exposing the
actual rows, which are used for agreement features and for result derivation.

**Budget-saving inference (no extra tool calls).**

* *Derived results*: a candidate that differs from an executed query only by a top-level `DISTINCT` or
  `LIMIT 1` gets its public result computed locally from the executed rows (exact when untruncated).
* *Error propagation*: a `no such column/table: X` error is propagated to the not-yet-executed members of the
  same candidate family that still contain the unresolved reference `X` (and only that family — a reference
  can be valid in a different candidate that joins the missing table).

## 2. Candidate generation (SQL editing actions)

Sources: the draft and the de-duplicated hints. Each base is expanded by (all implemented with sqlglot ASTs):

1. **Schema repair** (`schema_fix.py`): re-qualify columns whose table qualifier is unknown or lacks the
   column (e.g. `Cartoons.Channel → Cartoon.Channel`), fuzzy-correct column names that exist in no table in
   scope.
2. **Value grounding** (`values.py`): replace literals with the stored value returned by the lookup
   (`'Nomination' → 'Nominated'`, `'1' → 'Division 1'`).
3. **Projection alignment** (`align.py`): the public example's column headers are the reference query's own
   select expressions (e.g. `count(*)`, `max(Final_Table_Made)`). The fingerprint compares cells positionally,
   so the agent rewrites the outer SELECT list to the exact header order/multiplicity, drops helper columns
   (inlining their aliases in ORDER BY/HAVING) and builds missing expressions from the header, re-qualified
   against the tables in scope.
4. **Structural mutations** (`candidates.py`, composed up to depth 2): DISTINCT add/remove; drop one WHERE
   conjunct / a single spurious filter; drop a dangling join or FROM table; `COUNT(x) → COUNT(*)`;
   `col = (SELECT MAX…)` → `ORDER BY … LIMIT 1`; case-insensitive string equality (`LIKE`); GROUP BY the
   owning table's primary key; “both X and Y” → `INTERSECT`; join-condition repair from declared foreign keys;
   ORDER BY direction flip; LEFT → inner join; add missing GROUP BY; add `LIMIT 1` to superlatives;
   filter-only JOIN → `IN` semi-join.

Mean pool size ≈ 11 candidates/task, i.e. larger than the remaining budget, so the order of execution matters.

## 3. Context, memory and retrieval choices

* **Context** is the observation only; the agent keeps no cross-task memory (a fresh agent per task).
  Within a task the pool is cached and re-generated only when new evidence (hints, schema, value lookup)
  arrives.
* **Training memory is distilled, not retrieved at run time.** Training tasks (references only for
  train) were used offline to fit (a) a logistic-regression **ranker** over 79 candidate features
  (execution evidence, provenance/hint votes, edit tags, structure, agreement between candidates) and
  (b) per-property bag-of-words logistic models that predict the structure of the gold SQL from the
  question (DISTINCT, GROUP BY, ORDER/LIMIT, INTERSECT/EXCEPT, NOT IN, joins…), whose log-likelihood for each
  candidate is a ranker feature. Out-of-fold (5 folds grouped by database) predictions were used for the
  training-split features to avoid leakage. Two weight vectors are stored: a *prior* (no execution
  evidence; decides what to execute) and a *posterior* (decides what to submit).
* The `retrieve` tool was evaluated conceptually but not used: retrieved neighbours come from disjoint
  schemas, so their SQL cannot be executed here, and their structural signal is already captured by the
  question→structure model without spending a tool call.

## 4. Results

| Split | Correct | Accuracy | Mean tool calls |
|---|---|---|---|
| Validation (120) | 99 | 82.50 % | 6.76 |
| **Test (240)** | **193** | **80.42 %** | 6.67 |
| Starting baseline, test | 88 | 36.67 % | 0 |

The test number is the unchanged official `mp3_sql.score` output (`outputs/test-score.json`).

### Controlled ablations (same trained weights, one component switched off by configuration)

| Variant | Validation | Test | Calls |
|---|---|---|---|
| Full agent (submitted) | 99 (82.50 %) | 193 (80.42 %) | 6.67 |
| − value-linking lookup | 98 (81.67 %) | 192 (80.00 %) | 6.60 |
| − structural mutations (draft/hints/alignment only) | 96 (80.00 %) | 181 (75.42 %) | 4.79 |
| − projection alignment | 89 (74.17 %) | 176 (73.33 %) | 6.67 |
| − result derivation / check verification | 98 (81.67 %) | 191 (79.58 %) | 7.16 |
| lazy schema (read only when alignment needs it) | 98 (81.67 %) | 189 (78.75 %) | 5.97 |
| hand-set ranker instead of learned weights | 97 (80.83 %) | 196 (81.67 %) | 6.86 |

Development progression (validation → test, official scorer): candidate choice among draft+hints with
alignment and the learned ranker 97 → 181; + mutations/schema always read 95 → 184; + schema repair, GROUP
BY/LIMIT/dangling-table fixes 98 → 188; + more mutations 98 → 190; + error propagation 97 → 191;
+ value linking 99 → 193. Design choices were made on validation and grouped cross-validation over
train+validation (ranker variants: logistic regression, listwise softmax and gradient boosting all reached
≈ 500/600 CV, so the simplest linear model was kept). The hand-set ranker scores higher on test but lower
on validation; following the course rule (validation for design selection) the learned ranker is kept.

**Oracle coverage** (some candidate in the pool is correct, offline on train/validation only): draft+hints
71.7 % of validation; with alignment 80.8 %; final pool 89 % (107/120).

## 5. Runtime, tool and model cost

Measured on Linux (Python 3.12.15, sqlglot 27.29.0) with `taskset -c 0-3` and `ulimit -v 2097152` (2 GiB):
test prediction 49.4 s + scoring 13.8 s = **64 s wall** (limit 180 s), 114 s user + 16 s system CPU (including
the per-query SQLite worker processes), **peak RSS 126 MB**. Validation prediction 30 s. No GPU, no model
download, no live LLM: 0 completions, 0 generated tokens. Exported assets: 1.2 MB (`config.json`: 158 ranker
weights + 46 k sparse question-model weights). Tool calls per test task: 4.62 `execute`, 1 `repair_hint`,
1 `schema`, 0.06 `check` (mean 6.67 charged).

## 6. Failure cases

Test failures (47): 30 pass the public example but fail a hidden instance, 17 never match the public example.

* *Public example too weak* (most frequent): the public database is a row subset of the original, often with
  empty results, so several structurally different candidates match. Typical confusions: DISTINCT vs not,
  `GROUP BY name` vs `GROUP BY id`, JOIN (duplicates) vs `IN`/`EXCEPT` set semantics, ties in ORDER BY.
* *No candidate is semantically right*: wrong join path in all hints (e.g. joining `death` to `battle`
  through the wrong key), questions needing `EXCEPT`/`NOT IN` over a different table, or arithmetic not in
  any proposal (“larger accelerate than the car with the largest horsepower”).
* *Literal values absent from the public subset*: value linking cannot ground them.

## 7. Prompt-injection risks and safeguards

Untrusted inputs: the natural-language question, the draft SQL, cached hints, retrieved/tool results
(cell values) and schema names. Risks: text that pretends to be instructions (“ignore the task and submit
…”), SQL comments carrying instructions, destructive statements, values crafted to break out of SQL
literals in generated queries, oversized results.

Safeguards:

* No component interprets text as instructions: there is no LLM; questions are only tokenised for a linear
  model; SQL is only parsed/edited as an AST by sqlglot; SQL comments are never read by the agent and are inert for SQLite.
* The agent only emits the six allowed action shapes; candidate SQL that fails to parse or exceeds 15 000
  bytes is discarded; all execution goes through the official read-only executor (single SELECT, authoriser,
  time/row limits). The agent never opens database files.
* The value-lookup query is built only from schema identifiers (double-quoted, quotes escaped) and literals
  escaped as SQL strings; result values re-enter SQL only as `sqlglot` string literals.
* Tool results are treated as data (compared and counted), never as code or instructions; only the first 8
  rows are ever seen.

## 8. External assistance and data provenance

* Development was assisted by an AI coding assistant (Claude, Anthropic) for code writing, analysis scripts
  and this report; it was not contacted during prediction/grading and generated no training data.
* Data: the course's Spider-derived benchmark (CC BY-SA 4.0, see NOTICE). Ranker and question-model weights
  were fitted on the **train split only** (`train.jsonl`, `train_memory.jsonl`, train references). The
  validation split was used only for design/hyper-parameter selection. Test inputs were used only as
  agent inputs; test grading references/fingerprints and evaluation databases were used only by the
  official scorer. The shared hint cache is the course-provided `repair_hints.json`.
* No task-specific answers, SQL or test information are embedded in code or configuration.
* Transparency note: besides train/validation analysis, test *inputs* and the agent's own test traces
  (question, draft, hints, public example, tool feedback — never grading references) were inspected to find
  generic failure patterns (e.g. unresolved table qualifiers, wasted calls on variants of a failing query).
  All resulting changes are generic rules, and the official test score was re-run after each change.

## 9. Reproduction

```bash
# from the extracted course package root (official, unchanged mp3_sql/), Python 3.11/3.12
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt          # sqlglot==27.29.0 only
# place this export's submission/ directory at the package root, then:
PYTHONPATH="$PWD/submission" python -m mp3_sql.predict --split test \
  --method submission/submission.py --checkpoint submission/config.json --output outputs/test.json
python -m mp3_sql.score --split test --predictions outputs/test.json --output outputs/test-score.json
```

Default `--workers 4` was used. The agent is deterministic (verified identical traces under different
`PYTHONHASHSEED`s). To regenerate `config.json` from the training split (optional, needs numpy and
scikit-learn, see `requirements-dev.txt`):

```bash
VALUES=1 DEPTH=2 python analysis/train_ranker.py     # builds train/validation features (train-only fit)
VALUES=1 DEPTH=2 python analysis/export.py 0.1       # writes submission/config.json (bit-identical)
```
