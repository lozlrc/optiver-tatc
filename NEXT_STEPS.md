# Next steps — Optiver Trading at the Close

Execution roadmap for turning the working pipeline into a submitted, scored,
resume-ready result. Mechanical account steps live in `KAGGLE_HANDOFF.md`; this
file is the experiment plan on top of them.

**Current state:** pipeline complete, 19 tests green, leak-free (property probes
on within-day / across-day / cross-sectional features). Real `train.csv` is
downloaded and the v2 feature + tuning pass has run: purged CV MAE 6.255 and
81-day holdout MAE 5.861 (v1 was 6.265 / 5.873; zero-baseline 5.994). Phases 0
and 2-3 below are largely done offline; the remaining gates are the Kaggle
late-submissions (Phase 1, 4-5), which are user-driven.

---

## Phase 0 — Account mechanics (you, ~10 min) — see KAGGLE_HANDOFF.md
- [ ] Create Kaggle API token → `~/.kaggle/kaggle.json`, `chmod 600`
- [ ] Accept competition rules (link in handoff)
- [ ] `./scripts/download_data.sh` → `data/raw/train.csv` (611 MB)
- [ ] `uv run tatc-make-parquet` (or the loader) to convert/downcast once

## Phase 1 — Calibration late-sub (GATE — do before trusting any score)
This validates the one premise the research could not fully verify: that a late
submission's private score is comparable to the frozen leaderboard.
- [ ] Copy&Edit the py3.10 demo notebook (`sohier/optiver-2023-basic-submission-demo`)
- [ ] Submit the zero-prediction baseline → expect private ~5.8–6.0
- [ ] Submit one documented public notebook (candidates in KAGGLE_HANDOFF.md) →
      confirm its private score lands near its era-documented value
- **Decision:** if calibration scores are wildly off, stop and reassess the
  comparability assumption before investing in feature work. If they land in
  band, the "would have placed ~N of 3,225" framing is safe.

## Phase 2 — Real-data baseline (half a day)
- [ ] `uv run tatc-train` on real data → honest purged-CV MAE + holdout MAE
- [ ] Sanity vs public references: a plain LightGBM baseline should land ~5.53–5.55
- [ ] Late-submit this baseline model → record the real private score in README
- **Milestone:** first real number. Even ~5.55 is a legitimate top-40% line.

## Phase 3 — Feature v2 + tuning (the actual ML work — 2–3 weekends)
Push from baseline toward top-25% (~5.48–5.50) and ideally top-10% (~5.46–5.47).
Re-derive from public writeups; do not copy code. Highest-leverage, in order:
- [ ] **Cross-sectional features per (date_id, seconds_in_bucket):** ranks and
      z-scores of imbalance, WAP return, sizes (already have scaffolding — expand)
- [ ] **Historical/target-derived features:** per-stock rolling target stats,
      lagged realized returns (winner's biggest lever — guard leakage with the
      existing no-lookahead test)
- [ ] **Book microstructure:** far/near vs reference spreads, matched vs imbalance
      size ratios, WAP-vs-mid dislocation, bucket-position (seconds_in_bucket) effects
- [ ] **Regularization sweep:** LightGBM `num_leaves`, `min_child_samples`,
      `lambda_l1/l2`, `feature_fraction` — tuned on purged folds only
- [ ] **Feature selection ablation:** importance-pruned set vs full — report both
- [ ] Every new feature MUST pass `tests/test_features.py` no-lookahead check
- **Definition of done for this phase:** a CV↔LB alignment table (your CV MAE vs
  late-sub private MAE per iteration) — proving your validation is trustworthy is
  itself the strongest signal to an interviewer.

## Phase 4 — Ensemble + final submission (1 weekend, optional stretch)
- [ ] Add a second model family (CatBoost) and blend — winner used CatBoost+GRU+
      Transformer; even CatBoost+LGBM blend is a legitimate "heterogeneous ensemble" line
- [ ] Optional: online retraining via `revealed_targets` in the API loop (memory is
      the binding constraint on this Mac — document if you skip it)
- [ ] Train final model on all real data → upload `models/model.txt` + `features.json`
      as a **private** Kaggle Dataset
- [ ] Paste `notebooks/submission_template.py` into the py3.10 notebook, attach the
      dataset, submit → record final private score + percentile

## Phase 5 — Write up + publish
- [ ] README: final private MAE, "would have placed ~N of 3,225 (top X%)", the
      CV↔LB alignment table, ablation table (baseline → +features → +ensemble)
- [ ] `git remote add` + push (public repo — no AI attribution, already clean)

---

## Definition of done
A public repo with: a real private-leaderboard-equivalent MAE, an honest CV↔LB
alignment table, a leak-free feature pipeline with tests, and an ablation showing
the path from baseline to final. The number is verified, not claimed.

## Resume bullet (fill the blanks after Phase 4)
> Built a leak-free feature pipeline (purged walk-forward CV with embargo) and
> gradient-boosted ensemble for Optiver's Trading-at-the-Close market-microstructure
> competition; late-submission private MAE of **__.__ ** would have placed **top __%**
> of 3,225 teams. Validated no-lookahead via property tests; CV tracked leaderboard
> within **_._** MAE.

## Watch-outs (from the adversarial review)
- Late-sub public score shows **0.0000** — expected, not a bug (documented in README).
- Keep every submission inside the pinned py3.10 notebook (fresh py3.12 crashes with
  `ModuleNotFoundError: optiver2023.competition`).
- Features are computed on the **full frame before dropping unlabeled rows** — do not
  reorder those two steps (regression test `test_train.py` guards it).
- Served batches are downcast to **float32** to match training precision — keep it.
