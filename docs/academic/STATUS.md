# Academic project status

**Phase 07 · PASS · 22 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 06](phases/06.md) commit `402d22374f6971104bcabb8352bca311daff81e3`. Completed Phase 07 review-effort evaluation (20% LOC budget across 5 policies + 1,000 random permutations/fold) and TreeSHAP explanations (`phase07-dev`) for **KC1** and **JM1**. All **111 automated tests** pass (72 backend + 30 research + 9 frontend).

Working CLI command:
- `python -m ml_engine.research effort --dataset all --run-id phase07-dev --oof-run-id phase05-dev-v2 --figures-dir docs/academic/figures/phase07`

[Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 07](phases/07.md)

Next step: Phase 08 (explore clustering, optional) or Phase 09 (analytical SQLite store & read-only API) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
