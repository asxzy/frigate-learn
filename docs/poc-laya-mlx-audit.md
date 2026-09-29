# POC: laya-mlx for dataset audit — resource use vs SAM + VLM

**Date:** 2026-09-22 · **Machine:** Apple M1 (base), 16 GiB, macOS 26.5, .venv Python 3.13.13
**Constraint honored:** during this POC **only laya-mlx ran**. SAM and the VLM were
never started and never called; their numbers below are *recorded evidence* from
on-disk audit artifacts (`audit/*/decision.json` with `sam.json`/`vlm.json`
caches), `.hf-cache` weights, and `config.yaml` comments.

## Verdict

| Claim | Result |
|---|---|
| "laya-mlx uses less resource than SAM and VLM" | **True** on footprint: 0.79 GiB weights, ~1.2 GB peak, ~35 ms/question — vs SAM 3.1 (~3.2 GB weights, 1008 px/crop, local) and the VLM (Ornith-1.5-9B, remote, ~2–3 s/verdict per config). |
| "...for audit" (same decision quality as SAM+VLM) | **False.** laya-mlx is a *text-only* typed-decision model; it cannot see the crop. Fed deterministic numeric features it produced **zero discriminative signal** (decision accuracy 0.53 vs 0.89 majority baseline; 238/238 labels "empty"). Fed *language* it labels perfectly — but the pipeline has no language about a crop without running a vision model. |

**Bottom line:** laya-mlx does not replace SAM or the VLM in the audit pipeline.
It is an order of magnitude cheaper, and equally an order of magnitude less able:
it cannot segment, cannot read the image, and its numeric-state answers are
statistically indistinguishable from noise. The one narrow capability it showed
(read text flags and apply a "labels must agree" rule) is already done exactly and
for free by the deterministic decision engine (`audit/decision.py`).

## What was POC'd

`scripts/poc_laya_audit.py` (self-contained: stdlib + PIL + numpy + laya-mlx) runs
three experiments over the **238 cached audit decisions** (`211 KEEP / 27 DROP`,
all DROPs `vlm_conditions`: 21 `object_present`, 18 `bbox_covers`, 5
`class_mismatch`; classes: person 170, car 48, cat 20):

1. **Phase A — laya as blind verifier** (replacing the VLM's role): per sample,
   state = *deterministic image/box statistics only* (crop size, box margins,
   area fraction, aspect, frigate score, in-box luma mean/std, edge energy,
   flatness, colorfulness — PIL+numpy, no model). Questions mirror the blind VLM
   schema: `object_present` (noul), `box_covers` (noul), `label`
   (choice person/car/cat/empty), `audit_decision` (choice keep/drop).
2. **Phase B — laya as decision engine** over the *cached* SAM/VLM readings
   (state text contains sam class/confidence/mask geometry, geometry metrics, VLM
   `bbox_covers_object`/`class_label`); asks `audit_decision`.
3. **Probes** — synthetic extreme numeric states and simple prose states, to
   separate "model cannot use numbers" from "model cannot do the task".

Notes: every question sequence is truncated to the model's 512-token context
(`max_len`), so states were kept ~440 tokens (an earlier 1130-token state
truncated silently and produced degenerate answers). Reference answers are read
from cache only; `geometry`/`sam`/`vlm` fields were never recomputed.

## Resource use (measured vs recorded evidence)

| | **laya-mlx** (measured) | **SAM 3.1** (evidence, not run) | **VLM Ornith-1.5-9B** (evidence, not run) |
|---|---|---|---|
| Weights on disk | 846 MB FP16 (0.79 GiB) | ~3.2 GB in `.hf-cache` (`mlx-community/sam3-image`, config: 3.4 GB) | remote, 9B params (oMLX endpoint `192.168.1.200:4001`) |
| Peak memory | MLX peak 1.20 GB; RSS 984 MB→1.20 GB | not measured this run (local MLX, 1008 px) | on remote host |
| Load | cold 10.8 s (first ever load, incl. download), warm 1.1 s | not measured | not measured |
| Latency | 1 question: **p50 34.8 ms / p95 36.5 ms** (28.8 q/s); 4-question sample (~440 tok): p50 208 ms (4.8 samples/s) | not measured | config comment: "9B answers in ~2–3 s per verdict" |
| Where it runs | this Mac | this Mac (`backend: mlx`) | remote — pipeline is a thin HTTP client |

README benchmarks on M3 Max (13.4 ms p50, 146.8 q/s) vs our M1 base (34.8 ms,
28.8 q/s): ~2.6× slower latency, ~5× lower throughput — same hardware-class
downshift. Per-sample cost also scales with token count and with the number of
questions: each question gets its own encoder forward (laya does not reuse state
hidden states across questions).

## Phase A — blind verdict from numbers: no signal

| Metric | laya | trivial baseline |
|---|---|---|
| decision accuracy | 0.529 | 0.887 (always-KEEP) |
| DROP recall | 0.593 (16/27) | — |
| false-drop of KEEPs | 0.479 (101/211) | — |
| precision of a "drop" call | 16/117 = 0.137 | — |
| label agreement with SAM class | 0/238 (100% "empty") | 0.714 (always person) |

The noul heads do not separate anything:

| noul prob | ref KEEP (n=211) | ref DROP (n=27) |
|---|---|---|
| `object_present` mean (min–max) | 0.052 (0.00–0.30) | 0.051 (0.00–0.35) |
| `box_covers` mean (min–max) | 0.729 (0.60–0.84) | 0.735 (0.65–0.79) |

Identical within noise, and notice `box_covers` ≈ 0.73 for an empty-box sample —
the numbers simply do not move these heads.

**Probes confirm the mechanism.** With extreme synthetic *numeric* states
("strong person": 65% box area, high edge energy, high contrast) laya still
answers `label=empty` (p=0.94); `object_present` 0.26 while `box_covers` 0.88.
With one-line *prose* states it answered the classes well — **but those states
contained the class words themselves** ("A tall **person**...", "a silver sedan
**car**..."), so this only demonstrated text matching, not labeling. The
follow-up section below replaces this probe with non-leaking identity
descriptions.

(Confidence calibration is further distorted by the shipped temperature clamp —
`RuntimeWarning` at load — which caps several buckets at 0.1006; the *decisions*
above are unaffected conclusions, but probabilities in affected buckets cannot
be read as calibrated.)

## Phase B — decision engine over sensor readings: partial, and inferior to a rule

laya was given the *actual cached* SAM/VLM/geometry readings as text and asked to
apply the conservative rule (drop unless object present + box covers + classes
agree):

| Metric | laya | deterministic rule (`decision.py`) |
|---|---|---|
| accuracy | 0.908 | 1.000 (it wrote the reference) |
| DROP recall | 0.185 (5/27) | 1.000 |
| DROPs caught | 5/5 `class_mismatch` | all |
| [object_present / bbox_covers DROPs caught] | **0/22** | 22/22 |
| keeps dropped | 0/211 | 0 |

The pattern is unambiguous: laya implements the "labels must agree" branch
(vlm=cat vs sam=person → it says drop, 5/5) but **ignores explicit boolean
flags** — states containing `"bbox_covers_object": false, "class_label": ""`
(with instructions saying drop when no object is present) still produced
`keep` 22/22 times. The existing deterministic engine performs the same job
exactly, on every condition, at zero runtime cost — so this role has no value
to add.

## Synthesis

- **Resource premise holds.** Replacement of the perception stack would cut
  weights ~4× (0.81 vs 3.2+ GB), peak memory to ~1.2 GB, and per-verdict latency
  from seconds to tens of milliseconds — on the machine that already has to run
  SAM locally.
- **Functional premise fails.** The audit's two model steps are *perception*:
  SAM segments the crop, the VLM reads the image. laya-mlx is text-only; every
  attempt to shortcut the image with features produced answers
  indistinguishable from its priors (accuracy below the majority baseline, 100%
  empty labels, zero KEEP/DROP separation). Identity-level language does drive
  its label head — but only a vision model can produce such language, which is
  the thing laya was supposed to replace.
- **Where laya *could* add value (untested here, needs a vision→text pathway):**
  a cheap textual aggregation/triage layer *after* (or beside) a vision encoder
  that exports text labels — e.g. routing, shortlisting, or schema-safe rule
  application. That is a different architecture than today's audit, and the
  "move the VLM to the edge" claim would need the vision model to stay anyway.

## Follow-up: is the 0% label accuracy a script artifact?

The user pushed back that a working model cannot be wrong on every sample, so
the POC was re-examined end-to-end (results reproducible with
`--state-style numeric|descriptor`).

1. **No translation bug.** Six real samples were re-fed through the same code
   path; answers match the saved artifacts (`empty` everywhere, `present`
   0.09–0.38, small but real variance — the state does reach the model).
2. **State format ruled out.** Phase A was re-run with *descriptor states* —
   qualitative English derived deterministically from the same measurements
   ("The detector box covers a very large, bright, textured region (54.9% of
   the crop), mostly partly uniform with mid blue tones; it stands out
   moderately from its surroundings..."):

   | Metric | numeric state | descriptor state |
   |---|---|---|
   | **Label accuracy vs SAM+VLM agreed GT (n=212)** | **0.000 (all "empty")** | **0.000 (all "empty")** |
   | `object_present` noul ≥ 0.5 | 0/238 (no signal) | 169/238 — TP 159, FP 10, FN 58 (recall 0.73, precision 0.94) |
   | KEEP/DROP decision accuracy | 0.529 | 0.130 (drops 232/238) |

   Neither encoding moves the **label** head, but the **presence** head jumps
   from no signal to a real detector on descriptors — i.e. the model *reads*
   the descriptor text, it just cannot extract an object *identity* from
   pixel-level descriptions.
3. **Mechanism probe** (non-leaking, no class words in the state):

   | state | label |
   |---|---|
   | pixel description only ("very large, bright, textured region, blue tones") | empty (0.59) |
   | identity description ("a bipedal figure with arms and a head") | **person (0.89)** |
   | identity description ("four wheels, a windshield, metal panels") | **car (0.97)** |
   | identity description ("fur-covered animal with pointy ears, whiskers") | **cat (0.71)** |
   | numeric stats only | empty (0.94) |

**Conclusion:** the 0% label accuracy is real and structural, not a bug. The
label head is driven by *semantic descriptions of what the object is*; a
deterministic feature set (statistics, geometry, score) cannot express that.
The only non-vision source of such descriptions is the VLM — the very model
laya was meant to replace. The one useful signal found is descriptor-driven
*presence* triage (recall 0.73, precision 0.94 on local data) — a possible
cheap pre-filter in front of SAM/VLM, not a label or KEEP/DROP replacement.

## What each model actually receives (verified in code, nothing changed)

Data reality check: **all 238 stored images in this audit set are 1280×720 full
frames** (`assume_crop: false`; region-crop collection exists in the current
collector and requires `assume_crop=True` in the adapter, but this legacy
decision set is frame-mode). So for these samples, *the reference models also
saw the full frame*, not a crop:

| Model | Input (verified) | Asked |
|---|---|---|
| SAM 3.1 (`sam.py`) | stored image (resized to 1008) + Frigate box as geometric prompt + Frigate-vocabulary text candidates | segment the box; propose a class among the *given* candidates |
| VLM (`vlm.py`, `pipeline.py`) | `vlm.png` = stored image with the green Frigate box drawn | `bbox_covers_object` (bool) + `class_label` (noun); **blind** — told the allowed vocabulary, never the expected class, never SAM's guess |
| laya-mlx (this POC) | **no image at all** (text-only encoder); state text derived from the stored image + frame-relative box | see phases above |

The audit does **not** ask "does the image contain the Frigate label?" as a
yes/no — the VLM and SAM give independent blind readings, and the decision
engine compares them (SAM ≈ VLM ≈ Frigate) afterwards. The VLM was *deliberately*
blinded: pipeline v3 replaced the old schema of "six self-confirming booleans
that were told the expected class" (decisions written by the old schema are
detected and refreshed on `--resume`). Asking the VLM "does it contain the
Frigate label?" would reintroduce exactly that removed label leakage — noted but
**not changed**.

## Crop-only + yes/no verification framing (POC-side change only)

Per the follow-up request, the POC was extended (audit pipeline untouched): the
stored image is cropped to the Frigate box, the state contains **crop statistics
only** (no frame margins/geometry), and the multiple-choice label question was
replaced by the yes/no: *"The crop contains the object predicted by the Frigate
detector: a '<frigate_label>'. Decide whether this claim is true."* — noul
(0–1). Two crop-state flavors were run (`phase_a_verify_numeric`,
`phase_a_verify_descriptor`):

| Metric (n=238) | numeric crop state | descriptor crop state |
|---|---|---|
| `label_verify` range / p50 | 0.031–0.086 / 0.057 | 0.031–0.086 / 0.057 |
| vs ref KEEP (211 pos / 27 neg): accuracy / recall | 0.113 / 0.000 | 0.113 / 0.000 |
| vs ref present (217 pos / 21 neg): accuracy / recall | 0.088 / 0.000 | 0.088 / 0.000 |
| mean `label_verify` ref-KEEP vs ref-DROP | 0.057 vs 0.050 | 0.056 vs 0.046 |
| corr(`label_verify`, frigate_score) | −0.066 | — |
| KEEP/DROP decision accuracy | 0.126 | 0.147 |

The yes/no answer is pinned near 0.05 regardless of the crop content, the
claimed label, or the detector score: laya's noul head has **no grounds** to
affirm "the crop contains a car/person/cat" from statistics alone. The framing
change is correct (it is the right question to ask a verifier) but it does not
add signal — confirming the earlier finding: without vision or leaked labels,
laya cannot verify detections.

## Reproduce

```bash
export HF_HOME="$PWD/.hf-cache"          # keeps weights + run artifacts in-repo
.venv/bin/python scripts/poc_laya_audit.py --state-style numeric             # numeric state
.venv/bin/python scripts/poc_laya_audit.py --state-style descriptor          # descriptor state
.venv/bin/python scripts/poc_laya_audit.py --state-style verify --verify-state numeric
.venv/bin/python scripts/poc_laya_audit.py --state-style verify --verify-state descriptor
.venv/bin/python scripts/poc_laya_audit.py --limit 20                        # quick smoke
```

Artifacts (written by the script, no model other than laya runs):
`poc/laya-audit/summary.json` (sections: `phase_a_numeric`, `phase_a_descriptor`,
`phase_a_verify_numeric`, `phase_a_verify_descriptor`, plus the shared
resource/phase-B metrics), `poc/laya-audit/phase_a_{style}.jsonl`,
`poc/laya-audit/phase_a_verify_{flavor}.jsonl`, `poc/laya-audit/phase_b.jsonl`,
`poc/laya-audit/samples.json`.
Per-sample reference data: `audit/<sample_id>/decision.json` (+ cached
`sam.json`, `vlm.json` — read-only here).