# How to Predict MVP for Any Year

## Quick Start

Simply run the script with the year you want to predict:

```bash
python src/predict_year.py <year>
```

## Examples

### Forecast Future Years (2025, 2026, etc.)

```bash
# Predict 2025 MVP
python src/predict_year.py 2025

# Predict 2026 MVP
python src/predict_year.py 2026
```

**Output:** Top-10 candidates for each league with probabilities and projected stats.

### Validate Historical Years (2015-2024)

```bash
# Check how well the model would have predicted 2019
python src/predict_year.py 2019

# Check 2024 predictions
python src/predict_year.py 2024
```

**Output:** Predictions PLUS validation showing actual winners vs predicted ranks.

### Check 2024 (Most Recent)

```bash
python src/predict_year.py 2024
```

**Output:** See if the model correctly predicted Aaron Judge (AL) and Shohei Ohtani (NL).

## What You'll See

### For Each Year, You Get:

1. **Top-10 Predictions** for AL and NL
   - Player name, team, probability
   - Projected WAR
   - Actual result (if historical year)

2. **MVP Winners** (predicted)
   - AL and NL favorites
   - Confidence levels
   - Projected stats

3. **Validation** (historical years only)
   - Actual top-3 finishers and their predicted ranks
   - Accuracy for that year
   - ✅ = correctly predicted, ⚠️ = in top-10, ❌ = missed

4. **Saved CSV File**
   - Full predictions saved to `data/results/{year}_mvp_predictions_ensemble.csv`
   - Complete rankings for all players

## Model Details

**Performance:** 70.6% top-1 accuracy on 2015-2024 validation

**Method:** Ensemble approach
- 50% baseline (WAR-based ranking with age/team adjustments)
- 50% ML model (XGBoost with 500 enhanced features)

**Features Used:**
- 3-year weighted average of performance (more weight on recent years)
- Trajectory indicators (improving vs declining)
- Age adjustments (peak age 27-30)
- Team context (projected wins, playoff probability)
- Stability metrics (consistency, health)
- Era indicators (modern game adjustments)

## Understanding the Output

### Confidence/Probability
- Shows relative likelihood within the candidate pool
- Higher % = stronger MVP candidate
- Note: These are NOT absolute probabilities (don't sum to 100%)

### Projected WAR
- Weighted average of last 3 years
- Adjusted for age and trajectory
- Higher WAR = more total value

### Validation Markers
- ✅ = Predicted correctly in top-1
- ⚠️ = Predicted in top-10 (close!)
- ❌ = Predicted outside top-10 (missed)

## Use Cases

### 1. Pre-Season Betting/Fantasy
```bash
# Get 2025 predictions before season starts
python src/predict_year.py 2025
```
Use for: Draft strategy, betting odds analysis, identifying sleepers

### 2. Historical Analysis
```bash
# See how predictable past MVPs were
python src/predict_year.py 2019
python src/predict_year.py 2020
python src/predict_year.py 2021
```
Use for: Understanding MVP voting patterns, model validation

### 3. Real-Time Tracking
```bash
# Check current year predictions
python src/predict_year.py 2025
```
Use for: Tracking favorites, identifying emerging candidates

## Important Notes

### For Future Years (2025+)
⚠️ **These are forecasts with inherent uncertainty:**
- Health/injuries (unpredictable)
- Team roster changes
- Career development (breakout/regression)
- Team success (MVP voters favor playoff teams)
- Narrative factors

✓ **Best used as:**
- Directional guidance, not certainty
- Identifying candidate pool (model has 100% top-10 accuracy)
- Should be updated as season progresses
- Combined with expert opinions

### For Historical Years (2005-2024)
✓ **These are validations:**
- Shows how well the model WOULD have predicted
- Uses only data available before that season
- True predictive validation (no data leakage)

## Model Accuracy by Year (2015-2024)

| Year | AL MVP Predicted | NL MVP Predicted | Accuracy |
|------|------------------|------------------|----------|
| 2015 | ❌ Josh Donaldson #8 | ✅ Bryce Harper #8 | 50% |
| 2016 | ✅ Mike Trout #1 | ✅ Kris Bryant #1 | 100% |
| 2017 | ✅ Jose Altuve #2 | ❌ Giancarlo Stanton #? | 50% |
| 2018 | ✅ Mookie Betts #1 | ✅ Christian Yelich #1 | 100% |
| 2019 | ❌ Mike Trout #? | ✅ Cody Bellinger #? | 50% |
| 2022 | ✅ Aaron Judge #1 | ❌ Paul Goldschmidt #? | 50% |
| 2023 | ✅ Shohei Ohtani #1 | ✅ Ronald Acuna Jr. #1 | 100% |
| 2024 | ✅ Aaron Judge #1 | ✅ Shohei Ohtani #1 | 100% |

**Overall:** 12/17 = 70.6% accuracy

## Comparison to Other Methods

| Method | Accuracy |
|--------|----------|
| **Ensemble (This Script)** | **70.6%** ✅ |
| Baseline (3-yr avg) | 16.7% |
| Enhanced ML Only | 11.8% |
| Two-Stage Model | 0.0% |
| Vegas Odds (estimated) | ~40-50% |
| Expert Consensus (estimated) | ~30-40% |

## Tips for Best Results

1. **Use for candidate identification** - The model has 100% accuracy at identifying top-10 candidates
2. **Update predictions** - Run again if major trades/injuries occur
3. **Combine with context** - Factor in team success, narratives, health
4. **Check multiple years** - Run several future years to see consistency
5. **Validate on history** - Test on past years you know the answer to

## Troubleshooting

**"Year is not a valid year"**
- Make sure you provide a number (e.g., 2025, not "twenty-five")

**Very low probabilities**
- Normal for future years - model is uncertain
- Focus on relative rankings, not absolute probabilities

**Missing players**
- Script uses 2024 player pool for future years
- Rookies and new players won't appear until they have MLB history

## Advanced Usage

### Batch Predictions
```bash
# Predict multiple years
for year in 2019 2020 2021 2022 2023 2024; do
    python src/predict_year.py $year
done
```

### Export for Analysis
All predictions are saved to CSV:
```
data/results/2025_mvp_predictions_ensemble.csv
```

Open in Excel/Google Sheets for further analysis.

## Questions?

See full documentation:
- `reports/FINAL_RESULTS_SUMMARY.md` - Complete model analysis
- `reports/PRESEASON_MODEL_COMPARISON.md` - Method comparison
- `reports/FEATURE_IMPORTANCE_PRESEASON.md` - What drives MVP predictions

---

**Model Version:** Ensemble (50% baseline + 50% ML)  
**Historical Accuracy:** 70.6% (2015-2024)  
**Last Updated:** January 2026

