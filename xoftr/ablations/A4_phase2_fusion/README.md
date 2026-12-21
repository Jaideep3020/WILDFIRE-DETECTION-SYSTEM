# A4: Phase 2 fusion

**Question.** Built on the A3 recipe, does fusion that fixes A2's failures beat RGB alone under smoke?

**What changes (each answers an A2 finding).** Thermal as one relative-heat channel with random gain and offset; thermal dropout 50%
and RGB dropout 10% (modality dropout); a thermal auxiliary loss (0.3); no thermal leak outside the thermal view; a gate with a
learned smoke term κ·(opacity − 0.5). Settings: [`a4_settings.py`](a4_settings.py). Background: [`../RECALL_PLAN.md`](../RECALL_PLAN.md).

**Decision rule (validation only).** Smoke-0.8 Active recall +0.03 over A3, with clean recall at most 0.03 lower.

**Status: implemented and tested, not trained yet.**

```bash
python ablations/A4_phase2_fusion/run.py --quick     # 1 epoch, checks it trains
python ablations/A4_phase2_fusion/run.py --screen    # 4 epochs: validation recall and the gate's smoke weight per stage
python ablations/A4_phase2_fusion/run.py             # 30 epochs, compared with the A3 recipe, writes VERDICT.md
```
