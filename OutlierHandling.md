# Capital Gain Column Treatment

## Decision: No Transformation Required

The `capital_gain` column is kept as-is for Decision Tree and Random Forest models. Tree-based algorithms handle zero-inflated distributions naturally through automatic threshold splitting.

**Why no transformation:**
- High values are not outliers—they reflect real capital gains patterns and Census top-coding
- Log transformation unnecessary—trees are scale-invariant
- Binning redundant—trees perform optimal splits automatically
- Binary indicators add no new information—the zero vs non-zero split will be discovered during training
- Simpler approach maintains interpretability without sacrificing performance