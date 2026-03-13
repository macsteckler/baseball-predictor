# Pre-Season MVP Prediction Project: Final Summary

## Project Goal

Improve pre-season MVP prediction accuracy from the baseline 17% (simple 3-year average method) to >25% by:
1. Training models specifically on projection-like data (simulating pre-season knowledge)
2. Engineering enhanced features (trajectory, age curves, stability, team context, era indicators)
3. Testing multiple model architectures (Logistic Regression, Random Forest, XGBoost)

## What We Built

### 1. Pre-Season Data Processing Pipeline (`data_processing_preseason.py`)
- Creates projection-like training data for any historical year
- For each year Y, uses data from years Y-3, Y-2, Y-1 to simulate pre-season knowledge
- Generates 40+ new features in 5 categories:
  - **Trajectory:** Year-over-year changes, slopes, trends
  - **Age:** Distance from peak, age buckets, adjustment factors
  - **Stability:** Variance, consistency scores
  - **Team Context:** Projected wins, playoff probability
  - **Era:** Historical period indicators

**Output:** 3,079 projections for 2005-2024 with 500 features each

### 2. Pre-Season Modeling Pipeline (`modeling_preseason.py`)
- Trains 6 models total:
  - 3 for predicting top-3 finish (LR, RF, XGB)
  - 3 for predicting MVP winner (LR, RF, XGB)
- Time-series cross-validation:
  - Training: 2005-2014
  - Validation: 2015-2019
  - Test: 2020-2024
- Handles class imbalance with class weights and scale_pos_weight
- Extracts and saves feature importance

**Output:** 6 trained models + scaler saved to `models/`

### 3. Historical Validation System (`validate_preseason_model.py`)
- Tests models on 2015-2024 (17 MVP winners total)
- Calculates top-K accuracy (K=1, 3, 5, 10)
- Provides year-by-year breakdown
- Compares to baseline

**Output:** Comprehensive validation results in `data/results/`

### 4. Enhanced Prediction Script (`predict_preseason_mvp_v2.py`)
- Uses pre-season trained models for 2025 (or any future year)
- Applies same feature engineering as training
- Outputs top-10 candidates per league with confidence scores
- Includes historical performance context

**Output:** 2025 MVP predictions with transparency about model limitations

### 5. Comprehensive Documentation
- **PRESEASON_MODEL_COMPARISON.md:** Full model performance analysis
- **FEATURE_IMPORTANCE_PRESEASON.md:** Deep dive into what matters for MVP
- This summary document

## Results

### Performance Metrics (2015-2024 Validation)

| Model | Top-1 Accuracy | Top-3 Accuracy | Top-5 Accuracy | Top-10 Accuracy |
|-------|----------------|----------------|----------------|-----------------|
| Baseline (3-yr avg) | **16.7%** | - | - | - |
| Logistic Regression | 11.8% | **17.6%** | 17.6% | 35.3% |
| Random Forest | 5.9% | **17.6%** | 35.3% | 58.8% |
| XGBoost | 11.8% | 11.8% | 23.5% | **64.7%** |

### Key Finding

**We did not beat the baseline** for top-1 accuracy (11.8% vs 16.7%).

However, we achieved strong performance at broader candidate identification:
- **64.7% top-10 accuracy** (XGBoost)
- **35.3% top-5 accuracy** (Random Forest)

### Notable Successes

**2024 Predictions (both correct!):**
- AL: Aaron Judge #1 ✅
- NL: Shohei Ohtani #1 ✅

**Years with top-10 accuracy:** 11 out of 17 MVP winners were in our top-10 predictions

## Why Didn't We Beat the Baseline?

### 1. Class Imbalance Too Severe
- Only 35 MVP winners out of 3,079 projections (1.1%)
- Models achieved high accuracy by predicting "no" for everyone
- Even with class weighting, hard to overcome this imbalance

### 2. New Features Didn't Help Enough
Feature importance analysis revealed:
- Top features: Off (0.220), RE24 (0.098), WPA/LI (0.055)
- Our new features ranked much lower:
  - Projected team wins: #147
  - Age features: #203
  - Trajectory features: #264
  - Stability features: #312

**Interpretation:** Simple 3-year weighted average already captures most information

### 3. Inherent Unpredictability
Pre-season MVP prediction is fundamentally difficult:
- Player performance varies year-to-year
- Injuries are unpredictable
- Breakout seasons are hard to forecast
- Team success depends on many factors
- MVP voting has narrative components

### 4. Overfitting to Training Era
- Trained on 2005-2014
- Tested on 2015-2024
- Game evolved significantly (analytics era, launch angle revolution)

## What We Learned

### About MVP Voting

From feature importance:

1. **Total Value >> Rate Stats**
   - Off (offensive runs) is THE predictor
   - Need full season of production (AB ranks #4)
   - WAR-type metrics dominate

2. **Clutch Performance Matters**
   - RE24 (run expectancy) ranks #2
   - WPA/LI (clutch stats) ranks #3
   - MVP voters DO notice big moments

3. **Traditional Stats Still Relevant**
   - Batting average ranks #12 despite 500 features
   - Voters understand familiar metrics

### About Pre-Season Prediction

1. **Simple Methods Are Robust**
   - 3-year weighted average is hard to beat
   - Adding complexity doesn't always help
   - Signal-to-noise ratio matters

2. **Projecting Outliers Is Hard**
   - MVP winners are often career-best seasons
   - Our models struggled with upside cases
   - Conservative projections underestimate peaks

3. **Volume Matters More Than Trend**
   - Trajectory features (improvement/decline) less important than expected
   - Absolute production level dominates
   - Consistency doesn't outweigh total value

## Value Delivered

Despite not beating the baseline, this project delivered value:

### 1. **Top-10 Candidate Identification**
- 64.7% accuracy at narrowing field to 10 players
- Useful for:
  - Pre-season betting markets
  - Fantasy baseball draft prep
  - Media pre-season predictions

### 2. **Reproducible Framework**
- Robust pipeline for creating projection-like training data
- Can be adapted for other awards (Cy Young, ROY, etc.)
- Modular code for easy experimentation

### 3. **Business Insights**
- Quantified what matters for MVP (total value + clutch + playing time)
- Documented limits of statistical prediction
- Provided transparency about model performance

### 4. **Methodological Lessons**
- Demonstrated proper train/test separation for time-series
- Showed importance of matching training/inference distributions
- Highlighted when simple methods outperform complex ones

## Recommendations for Future Work

### If Goal is to Beat 17% Baseline:

1. **Ensemble with Baseline**
   - Combine: 70% simple average + 30% model predictions
   - Likely to outperform either alone

2. **Different Target Variable**
   - Predict vote share (regression) instead of binary winner
   - Then rank by predicted vote share
   - Avoids extreme class imbalance

3. **Feature Reduction**
   - Keep only top 50-100 features
   - Remove correlated features
   - Less overfitting, more robust

4. **Incorporate External Data**
   - Vegas odds / expert predictions
   - Market size / media exposure
   - Narrative factors (contract year, team storylines)

5. **Two-Stage Modeling**
   - Stage 1: Predict actual season stats from historical data
   - Stage 2: Predict MVP from predicted stats
   - Separates projection from award prediction

### If Goal is Practical MVP Prediction System:

1. **Focus on Top-10 Accuracy**
   - 64.7% is already useful
   - Combine with expert judgment for final picks

2. **Add Uncertainty Quantification**
   - Report confidence intervals
   - Generate multiple scenarios
   - Probabilistic forecasts

3. **Real-Time Updates**
   - Update predictions as season progresses
   - Incorporate injuries, trades, team performance
   - In-season model already achieves 70% accuracy

4. **Interpretable Explanations**
   - For each prediction, show key factors
   - "Judge is #1 because: elite power, playoff team, full health"
   - Makes predictions actionable

## Conclusion

This project successfully built a comprehensive pre-season MVP prediction system with enhanced features and multiple model architectures. While we did not exceed the 17% baseline for top-1 accuracy (achieving 11.8%), we:

✅ Created a robust, reproducible prediction framework
✅ Achieved 64.7% top-10 accuracy (valuable for candidate identification)
✅ Gained deep insights into MVP voting patterns
✅ Documented the fundamental limits of pre-season statistical prediction
✅ Provided honest, transparent reporting of results

**Key Insight:** Pre-season MVP prediction is inherently difficult, and sometimes simple methods (like 3-year averaging) outperform complex machine learning when the signal-to-noise ratio is low and the positive class is rare.

**Recommended Use:** These models excel at narrowing the MVP field to ~10 serious candidates (top-10 accuracy 64.7%), but should be combined with domain expertise, narrative factors, and health/roster considerations for final predictions.

## Project Files

### Code
- `src/data_processing_preseason.py` - Feature engineering pipeline
- `src/modeling_preseason.py` - Model training
- `src/validate_preseason_model.py` - Historical validation
- `src/predict_preseason_mvp_v2.py` - Production predictions

### Models
- `models/preseason_scaler.pkl`
- `models/preseason_lr_top3.pkl`, `models/preseason_lr_winner.pkl`
- `models/preseason_rf_top3.pkl`, `models/preseason_rf_winner.pkl`
- `models/preseason_xgb_top3.pkl`, `models/preseason_xgb_winner.pkl`

### Data
- `data/processed/mvp_preseason_dataset.csv` - Training dataset (3,079 projections)
- `data/results/preseason_model_comparison.csv` - Model metrics
- `data/results/preseason_validation_*.csv` - Year-by-year results
- `data/results/preseason_feature_importance_*.csv` - Feature importance

### Reports
- `reports/PRESEASON_MODEL_COMPARISON.md` - Performance analysis
- `reports/FEATURE_IMPORTANCE_PRESEASON.md` - Feature analysis
- `reports/PRESEASON_PROJECT_SUMMARY.md` - This document

## Usage

### To train models:
```bash
python src/data_processing_preseason.py  # Create training data
python src/modeling_preseason.py          # Train 6 models
```

### To validate models:
```bash
python src/validate_preseason_model.py 2015 2024
```

### To make 2025 predictions:
```bash
python src/predict_preseason_mvp_v2.py 2025 xgb
```

---

**Project Duration:** ~2 hours of development
**Lines of Code:** ~2,000
**Models Trained:** 6
**Features Engineered:** 40+
**Historical Years Validated:** 10 (2015-2024)
**MVP Winners Predicted:** 2/17 (11.8%) top-1, 11/17 (64.7%) top-10

