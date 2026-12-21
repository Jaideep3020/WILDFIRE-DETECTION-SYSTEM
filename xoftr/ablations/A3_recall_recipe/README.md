# A3: recall recipe

**Question.** Does a stronger RGB training recipe raise Active-fire recall on the unseen site?

**Change from the A2 RGB reference.** Class-weighted cross-entropy plus a focal-Tversky term on Active (α 0.7 for missed fire,
β 0.3 for false alarms), scale augmentation 0.4–1.4 for the altitude change, 30 epochs, and a weight moving average (EMA 0.999).
Settings: [`a3_settings.py`](a3_settings.py).

**Decision rule (validation only).** Both validation clean and smoke-0.8 Active recall must rise by more than 0.03, with precision at least 0.3.

**Result: helps.** Validation recall +0.046 clean and +0.040 under smoke 0.8; test recall 0.336 → 0.401 (0.521 → 0.542 at the
alarm threshold). Single seed. Run: `S_graminoid_rgb_xoftr_pooled_b0_color_e30_s42_158f3eee`. Full table: README section 11.5.

```bash
python ablations/A3_recall_recipe/run.py --quick      # 1 epoch, a run check
python ablations/A3_recall_recipe/run.py --split graminoid
```
