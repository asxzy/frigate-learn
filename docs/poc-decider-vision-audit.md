# POC: `Mapika/decider-2b-vision` as the audit's visual verifier

Follow-up to the laya-mlx POC. laya-mlx failed on the audit task because it is
**text-only** — its encoder takes a text state and returns a calibrated
probability over options, so it never sees the image (all 238 stored images in
this dataset are 1280×720 full frames; the old decision cache predates
region-crop collection). `decider-2b-vision` is the same one-pass "typed
decision" idea but **built on Qwen3.5-2B's vision-language model**: an image
plus a lettered question yields a calibrated probability at a single answer
slot, no generation. Apache-2.0, 4.1 GB bf16, runs on Apple Silicon (MPS),
`pip install decider-ai`.

Constraint honored as before: **only decider-2b-vision ran on this machine.**
SAM/VLM were never started; their behaviour is taken from the cached
`audit/<id>/{sam,vlm,decision}.json` artifacts (read-only).

## What was fed to it

Per sample, one forward pass per input variant (238 samples, both variants):

| variant | image | questions (lettered options, one slot) |
|---|---|---|
| `vlm` | cached `vlm.png` = stored frame + green Frigate box, downscaled to ≤1024 px — identical in spirit to what the reference VLM receives (`vlm.py` renders the box, `max_size=1024` before encoding) | blind label: *"What object is inside the marked rectangle?"* [person, car, cat, no object present] · *"Does the marked rectangle tightly cover the main object?"* [yes, no] · claimed: *"Does the image contain the object the detector labeled as '\<frigate label\>'?"* [yes, no] |
| `crop` | Frigate-box crop of the stored image only (the "cropped image only" framing; matches the region-crop training-domain invariant) | blind label: *"What object is shown in the image?"* · claimed (as above) |

The reference VLM/SAM are **not** asked "does it contain the Frigate label?" —
they give blind independent readings and the decision engine compares them
(pipeline v3 deliberately blinded the VLM). The claimed yes/no is an extra
question only decider answers.

## Results (238 samples, ~2 s/sample on M1 MPS)

| metric | `vlm` (frame+box) | `crop` (box only) |
|---|---|---|
| label accuracy vs SAM+VLM agreed GT (212) | **0.9906** | **0.9953** |
| per class (GT n) | person 145/147 · car 45/45 · cat 20/20 | person 146/147 · car 45/45 · cat 20/20 |
| label == reference VLM reading (all 238) | 230/238 = 0.966 | 225/238 = 0.945 |
| GT misses | 2 (both "person" read as "no object", p≈0.58/0.71) | 1 (same hard sample) |
| DROPs caught (27) | 24/27 = 0.889 | 15/27 = 0.556 |
| └ object_present (21) -> "no object present" | 18/21 | 12/21 |
| └ class_mismatch (5) -> read as "cat" | 2/5 | 2/5 |
| false-drops of KEEPs (211) | 29/211 = 0.137 | 1/211 = **0.005** |
| claimed yes/no == ref KEEP | 0.958 | 0.958 |
| decision accuracy (conservative rule: label present + covers + label==Frigate) | 0.866 | 0.945 |

Notes: the two GT misses are genuinely hard crops (`33a6fe00`, `34ec52fb` —
small/poorly lit persons; the model picks "no object present" with moderate
confidence). On the 21 reference-VLM-empty boxes the box-drawn variant says
"no object present" 18× and "covers = no" 19× — i.e. it independently detects
absent objects. The conservative decision rule above is the VLM-role estimate
only; the audit's final rule additionally uses SAM's mask geometry, which
decider (no segmentation) cannot replace.

## Resource usage (Apple M1, 16 GB, MPS fp16)

| | decider-2b-vision (measured) | reference VLM (evidence: config/cache, not run) | SAM 3.1 MLX (evidence: cache) |
|---|---|---|---|
| weights | 4.43 GB on disk (2.21 B params) | remote ~9B oMLX server | 3.2 GB mlx |
| load | ~8–11 s | — | — |
| RSS | ~6.2 GB peak | — | — |
| per sample | 1.2 s (crop) / 3.7 s (vlm, 1024px) on M1 MPS | ~2–3 s/verdict (network, config comment) | per-crop local |

One 2.2B local model replaces the 9B remote VLM's blind reading at comparable
latency with **no network dependency**; it additionally answers presence,
coverage and the claimed-label verification in the same forward pass. It
cannot produce SAM's segmentation masks — geometry gates stay with SAM or a
different mechanism.

## Limitations

English only; 2/212 agreed-GT misses (person crops read as empty); partial
class-mismatch catch (2/5, sometimes "no object present" instead of "cat");
the `crop` variant favours precision (0.005 false-drop) over drop recall
(0.556), the `vlm` variant the reverse (0.889 recall, 0.137 false-drop);
`decider-ai` declares `numpy<2` but runs fine on numpy 2.5.3 (kept, so
`sam3-mlx` keeps its ≥2.3.5 requirement).

## Reproduce

```bash
export HF_HOME="$PWD/.hf-cache"
.venv/bin/pip install decider-ai          # pins numpy<2 in metadata; numpy 2.5.3 works at runtime
.venv/bin/python scripts/poc_decider_audit.py --variant both        # 238 samples, both variants
.venv/bin/python scripts/poc_decider_audit.py --variant crop --limit 10   # smoke
```

Artifacts: `poc/decider-audit/summary.json` (sections `phase_decider_vlm`,
`phase_decider_crop`, `load`, latency), `poc/decider-audit/phase_decider_{vlm,crop}.jsonl`
(per-sample: label/covers/claimed probs + choices), `scripts/poc_decider_audit.py`.