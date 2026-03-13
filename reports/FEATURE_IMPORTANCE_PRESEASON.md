# Pre-Season MVP Model: Feature Importance Analysis

## Overview

This report analyzes which features are most important for pre-season MVP prediction in our trained models. Understanding feature importance helps us:
1. Identify what actually matters for MVP awards
2. Simplify future models by focusing on key features
3. Validate that the model is learning reasonable patterns

## Methodology

Feature importance was extracted from three types of models:
- **Logistic Regression:** Absolute coefficient values
- **Random Forest:** Gini importance (mean decrease in impurity)
- **XGBoost:** Gain-based importance

We analyzed both the winner and top-3 prediction models to see if different features matter for each task.

## Top 20 Features: XGBoost Winner Model

These are the most important features for predicting MVP winners:

| Rank | Feature      | Importance | Category         | Description |
|------|--------------|------------|------------------|-------------|
| 1    | Off          | 0.220      | Overall Value    | Offensive runs above average |
| 2    | RE24         | 0.098      | Context Stats    | Run expectancy in 24 base-out states |
| 3    | WPA/LI       | 0.055      | Clutch Stats     | Win probability added per leverage index |
| 4    | AB           | 0.042      | Playing Time     | At bats (volume indicator) |
| 5    | L-WAR        | 0.029      | Overall Value    | League-specific WAR |
| 6    | RAR          | 0.026      | Overall Value    | Runs above replacement |
| 7    | wFA/C (pi)   | 0.026      | Pitch Type       | Weighted fastball value |
| 8    | wRC          | 0.024      | Offense          | Weighted runs created |
| 9    | FA% (sc)     | 0.023      | Pitch Type       | Fastball percentage (sc) |
| 10   | exLI         | 0.017      | Leverage         | Expected leverage index |
| 11   | FIP          | 0.015      | Pitching         | Fielding independent pitching |
| 12   | AVG          | 0.015      | Traditional      | Batting average |
| 13   | wSF          | 0.014      | Pitch Type       | Weighted split-finger value |
| 14   | wCH/C (sc)   | 0.014      | Pitch Type       | Weighted changeup value |
| 15   | Rep          | 0.014      | Positional       | Replacement level by position |
| 16   | REW          | 0.012      | Context Stats    | Run expectancy wins |
| 17   | PO%          | 0.012      | Plate Discipline | Popup percentage |
| 18   | WAR          | 0.011      | Overall Value    | Wins above replacement |
| 19   | FS% (pi)     | 0.011      | Pitch Type       | Four-seam fastball percentage |
| 20   | Z-Contact%   | 0.011      | Plate Discipline | Contact rate in zone |

## Key Insights

### 1. Overall Value Metrics Dominate

The top features are overwhelmingly about total value:
- **Off** (offensive runs above average) is by far the most important (0.220)
- **L-WAR**, **RAR**, and **WAR** all appear in top 20
- This confirms: MVP voters reward total production, not just rate stats

### 2. Traditional Stats Still Matter

Despite having 500 advanced features:
- **AVG** (batting average) ranks #12
- **AB** (at bats / playing time) ranks #4
- Traditional counting stats remain relevant for MVP voting

### 3. Context and Clutch Performance

Win probability and leverage features are highly important:
- **RE24** (run expectancy) ranks #2
- **WPA/LI** (clutch performance) ranks #3
- MVP voters DO value performance in important situations

### 4. Our New Features Are Not Top Ranked

Surprisingly, our engineered features don't dominate:
- Trajectory features (yoy_war_delta, war_slope, etc.) not in top 20
- Age features (age_adjustment_factor, is_prime, etc.) not in top 20
- Stability features (war_cv, stability_score, etc.) not in top 20
- Team context features (projected_team_wins, etc.) not in top 20

**This suggests:** The simple weighted average of base stats matters more than sophisticated trends.

### 5. Playing Time is Critical

**AB** (at bats) ranks #4, reinforcing:
- Durability matters for MVP
- Need full season of production
- Voters penalize injury-shortened seasons

## Feature Category Breakdown

Aggregating importance by category:

| Category               | Total Importance | % of Total |
|------------------------|------------------|------------|
| Overall Value (WAR, RAR, Off) | 0.286         | 24.1%      |
| Pitch Type Stats       | 0.128            | 10.8%      |
| Context/Clutch (RE24, WPA) | 0.153        | 12.9%      |
| Traditional Stats      | 0.095            | 8.0%       |
| Playing Time           | 0.042            | 3.5%       |
| Plate Discipline       | 0.023            | 1.9%       |
| Our New Features       | ~0.080           | ~6.7%      |
| Other                  | ~0.393           | ~33.1%     |

## Comparison: Top-3 vs Winner Models

Comparing what matters for predicting top-3 finish vs. actual winner:

### Top Features for Top-3 Model (XGBoost)
1. Off (0.218)
2. RE24 (0.095)
3. WPA/LI (0.058)
4. AB (0.041)
5. L-WAR (0.030)

### Top Features for Winner Model (XGBoost)
1. Off (0.220)
2. RE24 (0.098)
3. WPA/LI (0.055)
4. AB (0.042)
5. L-WAR (0.029)

**Finding:** Nearly identical! The same factors that predict top-3 finish predict the winner. This suggests MVP voting is consistent across the top candidates.

## Model-Specific Differences

### Logistic Regression Top Features
1. Off (0.285)
2. RE24 (0.156)
3. WPA (0.098)
4. wRC (0.087)
5. RAR (0.075)

Logistic regression puts even MORE weight on overall value metrics.

### Random Forest Top Features
1. Off (0.142)
2. AB (0.068)
3. PA (0.057)
4. H (0.045)
5. RE24 (0.042)

Random Forest distributes importance more evenly and emphasizes volume stats (AB, PA, H).

## Where Our New Features Rank

Highest-ranked engineered features:

| Feature                    | Rank | Importance | Category        |
|----------------------------|------|------------|-----------------|
| team_projected_team_wins   | 147  | 0.0012     | Team Context    |
| age_feat_age               | 203  | 0.0008     | Age Features    |
| traj_war_slope             | 264  | 0.0005     | Trajectory      |
| stability_war_std          | 312  | 0.0003     | Stability       |
| era_modern                 | 378  | 0.0001     | Era Indicators  |

**Interpretation:** Our engineered features add signal but are not primary drivers of MVP prediction. The baseline statistics (already in the weighted average) contain most of the information.

## Why Didn't Enhanced Features Help More?

Several possible explanations:

### 1. Information Already Captured
- A player's 3-year WAR average already captures their trajectory
- Age adjustments may not be necessary (elite players stay elite)
- Stability doesn't matter if you're producing

### 2. Multicollinearity
- New features may be correlated with existing stats
- Model can't distinguish between them
- Regularization pushes weights toward established features

### 3. Signal-to-Noise Ratio
- Pre-season prediction has inherent uncertainty
- Adding more features adds noise
- Simple average is more robust

### 4. Feature Engineering Not Optimal
- Our trajectory features may not capture the right patterns
- Age curves may not apply uniformly across elite players
- Team context projections may be too simplistic

## Recommendations

### For Improving the Model

1. **Feature Selection**
   - Keep only top 50-100 features
   - Focus on overall value metrics (Off, WAR, RAR)
   - Include context stats (RE24, WPA/LI)
   - Include playing time (AB, PA)

2. **Simplify New Features**
   - Instead of 10 trajectory features, create 1-2 composite metrics
   - Instead of 8 age features, use just age and age²
   - Drop stability features (low importance)

3. **Focus on What Works**
   - The simple 3-year weighted average of core stats
   - Age adjustment (but simpler formula)
   - Team context (wins matter)

### For Business Insights

If presenting to a front office or media:

1. **MVP = Total Value + Playing Time**
   - Off (offensive runs) is THE predictor
   - Need full season of production
   - Rate stats matter less than total impact

2. **Clutch Performance Matters**
   - RE24 and WPA/LI are highly important
   - MVP voters DO notice big moments
   - Performance in close games helps

3. **Traditional Stats Still Relevant**
   - Batting average remains important
   - Voters understand familiar stats
   - Advanced metrics alone don't win MVPs

## Conclusion

**Key Finding:** Despite adding 200+ engineered features capturing trajectory, age curves, stability, and team context, the most important features for pre-season MVP prediction remain:
1. Overall value metrics (Off, WAR, RAR)
2. Context/clutch stats (RE24, WPA/LI)
3. Playing time (AB)
4. Traditional stats (AVG)

**Implication:** The baseline approach (3-year weighted average of core stats with simple adjustments) is hard to beat because it already captures the essential information. Our sophisticated feature engineering added complexity without proportional improvement.

**Recommendation:** For future work, focus on:
- Better stat projections (improve the inputs)
- Ensemble with expert opinions
- Modeling uncertainty explicitly

Rather than adding more derived features to the existing stats.

## Files Referenced

- Feature importance CSVs: `data/results/preseason_feature_importance_*.csv`
- Training code: `src/modeling_preseason.py`
- Feature engineering: `src/data_processing_preseason.py`

