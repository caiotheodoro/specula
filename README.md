<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mark-dark.svg">
    <img src="docs/assets/mark-light.svg" alt="" width="70" height="72" align="absmiddle">
  </picture>
  &nbsp;specula
</h1>

<p align="center"><strong>A seeded FDA food-label generator, a 21 CFR verifier used as the oracle, and the SFT and GRPO scripts that train against it.</strong><br>
The fine-tune does not review labels yet. Its last recorded evaluation scored 0.000 recall: see <a href="#status">Status</a>.</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-666660?style=flat-square&labelColor=111111" alt="Python 3.11 or newer">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-666660?style=flat-square&labelColor=111111" alt="License: Apache-2.0"></a>
</p>

<p align="center"><a href="#status"><strong>Status</strong></a> · <a href="#run">Run</a> · <a href="#targets-golden-benchmark-held-out-seed-zero-contamination">Targets</a> · <a href="#risks-honest">Risks</a></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
    <img src="docs/assets/hero-light.svg" alt="Three wedges stand on a line, each named for a line printed on a food label: serving size, calories, sodium. Below the line each has a mirror image of the same height. Serving size and calories mirror exactly. The sodium wedge is cut and its tip has slipped aside, in green." width="880">
  </picture>
</p>

<p align="center"><sub>Above the line, a value printed on a food label; below it, the value the oracle recomputes from the regulation. A match is an exact mirror. Sodium does not match, so the label is flagged. The heights are not data.</sub></p>

**Fine-tune a multimodal Qwen3.8-27B (28B, Apache-2.0) on Modal/GCP free
credits so it beats frontier models at FDA food-label compliance review.**

That sentence is the goal the repo was started with. It is a target, not a
result, and it has not been met: see [Status](#status).

A label image goes in → a cited compliance report comes out
(`PASS | FLAG` + per-violation severity, exact 21 CFR citation, correction).
Full process automation: intake → rule application → verdict → report.

This is the first of four parallel repos (`specula`, `suture`,
`plumb`, `habeas`) built on one shared methodology (see `docs/methodology.md`):
seeded synthetic generator + deterministic verifier-as-oracle + RLVR, the
recipe that already made a 1.7B LoRA beat a frontier model on financial
reconciliation (ReconForge). Here the model is 16× bigger, multimodal, and
trained in the cloud on free credits.

## Status

**0.000 severity-weighted recall** on the held-out benchmark (seed 777, n=1000,
734 FLAG). That is the fine-tuned adapter, and it is every other model scored
too. The rows are copied from [`docs/BENCHMARK.md`](docs/BENCHMARK.md). Commit
`e60ff45` introduced that report under the message "Report P6 oracle eval: RLVR
collapsed to always-PASS on seed 777."

| Model | Severity-w. recall | CRITICAL recall | HIGH recall | Precision | Parse |
|---|---|---|---|---|---|
| **Specula (Qwen3.8-27B QLoRA + RLVR)** | 0.000 | 0.000 | 0.000 | 1.000* | 0.998 |
| VL SFT baseline (`sft-final`, **val** n=196) | 0.000 | 0.000 | 0.000 | 1.000* | 0.786 |
| GPT-5.6 Luna (zero-shot, vision) | 0.000 | 0.000 | 0.000 | 1.000* | 0.989 |

`*` Precision is vacuous. No row emitted a violation with a valid type and
severity id, so the denominator is empty. The report says not to treat it as skill.

- **The RL stage collapsed.** The adapter answered PASS on 997 labels and FLAG
  on 1, and 2 were unparseable. Its verdict accuracy, 0.267, is what always
  answering PASS scores.
- **GPT-5.6 Luna** flagged 988 labels (verdict accuracy 0.726). None of its 5239
  violation objects used the ids in `CONTRACTS.md`, so its recall is 0.000 as
  well. The scorer does not map free-text types onto those ids
  (`docs/DECISIONS.md`).
- Six other vision models were probed on 5 to 24 labels each. All score 0.000,
  and the report calls those samples too small to rank.

Not measured, not done:

- No head-to-head against the models named in Targets. Qwen3.8-2.4T-A95B was not
  in the catalog that was tried, the hosted DeepSeek v4-flash API rejects images,
  and base Qwen3.8-27B zero-shot was not run.
- No Targets row is met. Recall is 0.000 against targets above 0.95, parse is
  0.998 against 100%, the precision figure is vacuous, and citation accuracy is
  not in the report.
- The raw eval outputs are not committed (`*.jsonl` is gitignored), so a clone
  cannot recompute the table.
- Work after the report has no recorded evaluation. The system prompt now lists
  the contract ids (`4764d62`), a schema-locked SFT run finished
  (`docs/DECISIONS.md`, 2026-08-19), and the training code now defaults to
  Qwen2.5-VL-7B because "27B was too slow for the GPU budget" (`8405afd`).

What does run: the generator, the oracle, the scorer and the contamination
probe in `forge/`. The sections below this one were written at P0 and still
describe the 27B plan. `docs/HANDOFF.md` has the state of each phase.

## Run

```sh
cd forge && uv sync --extra dev && uv run pytest -q      # oracle + generator green
make sync && make validate                   # exit gate
```

The first line is the light one. `forge` depends on pydantic, pillow, numpy and
click, and its 46 tests pass. The second also syncs `model/`, which pulls torch
and transformers.

## Why this niche

- **The multimodal 27B is the weapon, not a coincidence.** Labels are images.
  Frontier VL models hallucinate exact thresholds and citations; we fine-tune
  against the regulation as a deterministic oracle.
- **"Perfect level" is approachable.** The whole rule surface is public law:
  21 CFR Part 101 (labeling) + 21 CFR Part 104 (nutrient content claims) +
  FALCPA allergen rules + 2026 "healthy" and front-of-package (FOP) rules.
  A verifier engine recomputes every flag from the label's structured fields,
  so the RLVR reward is exact, not judged.
- **Public ground truth exists.** openFDA recalls, CAERS, and published FDA
  warning letters give real violation patterns — zero proprietary data.
- **Recurring market.** Every CPG launch needs label review ($500–5k/label
  consulting); rule churn (2026 "healthy", FOP) makes it recurring; pre-market
  labels are confidential → on-prem deployability is a moat.

## The process (end-to-end, fully automatable)

1. Intake label image(s) (front panel, Nutrition Facts, ingredients, net wt).
2. Normalize (OCR where needed; the model reads pixels directly).
3. Extract structured fields: product name, serving size + household measure,
   servings per container, Nutrition Facts panel (calories + all mandatory
   nutrients + %DV), ingredient list (allergens), claims (nutrient content,
   health), net quantity, statement of identity, FOP symbols.
4. Apply rule engine (the oracle): RACC serving-size category (§101.12),
   %DV calculation, nutrient-content claim thresholds (§101.13, §101.54–60),
   authorized health-claim list, top-9 allergen declarations (FALCPA +
   sesame), "healthy" criteria (2026), FOP rule (2026), formatting/units.
5. Emit verdict JSON: `PASS | FLAG`, list of `{violation_type, severity,
   cfr_citation, observed, expected, correction}`. Human signs off.

## Benchmark contracts

See `CONTRACTS.md` — fixed taxonomy (violation classes + severity weights),
scoring functions, contamination scheme, benchmark rules. Nothing in this repo
may change the contracts without a DECISIONS.md entry and measured evidence.

## Directory layout

```
forge/      seeded label generator + CFR verifier-as-oracle + contamination
            monitor + golden benchmark (uv project, package specula_forge)
model/      multimodal dataset builder, QLoRA SFT, GRPO RLVR, ReST-EM,
            benchmark eval, frontier head-to-head, HF model card
            (package specula_model)
cloud/      Modal app + Dockerfile + checkpoint sync + GCP spot scripts
eval/       deterministic golden harness (no LLM judges for core metrics)
docs/       corpus (CFR reference), DECISIONS.md, BENCHMARK.md, HANDOFF.md,
            methodology.md, study results
```

Not in the tree yet: ReST-EM, the HF model card, the CFR corpus and the study
results. `cloud/` also holds AWS launchers.

## Targets (golden benchmark, held-out seed, zero contamination)

None of these is met today. See [Status](#status).

| Metric | Target |
|---|---|
| Critical-violation recall (undeclared allergen, false claim, wrong serving size) | **> 98%** |
| Overall violation precision | **> 95%** |
| Citation exact-match accuracy | **> 95%** |
| Parse rate (schema-valid JSON) | 100% |
| Severity-weighted recall (weights in CONTRACTS.md) | **> 0.95** |

Head-to-head vs **Qwen3.8-2.4T-A95B**, **DeepSeek v4-flash**, base
**Qwen3.8-27B** zero-shot — same inputs, same scoring.

<details>
<summary>The plan as first written: training stack, cloud budget, phases</summary>

Written before any training run. Nothing in it is a result.

## Training stack (SOTA 2026)

1. **SFT cold-start** — QLoRA (4-bit NF4) on verifier-filtered traces
   distilled from a stronger model (Qwen3.8-2.4T-A95B / DeepSeek). RLVR data
   is never mixed into SFT.
2. **RLVR** — GRPO with the Dr. GRPO fix (drop per-token length norm),
   DAPO-style decoupled clip (high 1.0 / low 0.2) + dynamic sampling of
   non-saturated prompts, G≈8–16, outcome-verifier-as-oracle only.
3. **Self-play** — ReST-EM / expert iteration (sample → verifier-filter →
   SFT) plus one s1-style curation pass (~1k high-difficulty traces).
4. **Judges** — pairwise, position-swapped, temp 0, majority of 3, bootstrap
   CIs; only for residual prose, never for core verdicts.

## Cloud (free credits)

- **Modal (primary):** `your-modal-profile` profile active, $30/mo free credit,
  L4 24GB ≈ 37 GPU-hrs/mo. SFT (~15–20 GPU-hr) + RLVR (~20–40 GPU-hr) fits in
  ~2 monthly credit cycles. Checkpoints on a Modal Volume (free 1 TiB).
- **GCP (fallback):** `your-gcp-project` (you@example.com,
  Compute API enabled, GPU quota limit 1000). Spot L4/A100 marathon under
  `cloud/gcp_spot.sh`.
- **Verify before training:** smoke LoRA on the base model to confirm
  Qwen3.8-27B DeltaNet fine-tuning tooling (model released Aug 2026).
  Fallbacks: TRL+PEFT, or Qwen3.8-27B-FP8 base.

## Phases

- **P0** scaffold + CONTRACTS (this repo state)
- **P1** CFR oracle engine (`forge` verifier) + hand-verified CFR test cases
- **P2** label generator (planted violations from real openFDA patterns) +
      golden benchmark
- **P3** multimodal dataset builder + QLoRA SFT on Modal
- **P4** GRPO RLVR against the oracle
- **P5** self-play + judge calibration
- **P6** full benchmark head-to-head + model card + writeup

</details>

## Risks (honest)

- **Tooling maturity** for the 3-day-old DeltaNet architecture — smoke LoRA
  first (P1 gate).
- **Label-rendering fidelity** — synthetic labels must look like real scanned
  packs; augment with OCR noise, rotation, glare, perspective.
- **Legal** — review-assist only, human sign-off; the benchmark demonstrates
  capability, not a compliance guarantee.

## License

Apache-2.0. See [LICENSE](LICENSE).
