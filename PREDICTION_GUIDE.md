# 2025 MVP Prediction Guide

## Quick Start

The trained models can predict the 2025 MVP winner based on current season statistics!

## Method 1: Automatic Data Collection (Recommended)

Automatically fetch current 2025 season stats and make predictions:

```bash
cd baseball-predictor
source venv/bin/activate
python src/predict_mvp.py
```

This will:
1. Collect current 2025 statistics from FanGraphs via pybaseball
2. Process and feature engineer the data
3. Run predictions using the XGBoost model
4. Show top 10 candidates for each league (AL and NL)
5. Save results to `data/results/2025_mvp_predictions.csv`

### Custom Options

```python
from src.predict_mvp import predict_2025_mvp

# Predict both leagues, top 10 candidates each
predictions = predict_2025_mvp(model_name='xgboost', league=None, top_n=10)

# Predict AL only
al_predictions = predict_2025_mvp(model_name='xgboost', league='AL', top_n=10)

# Predict NL only
nl_predictions = predict_2025_mvp(model_name='xgboost', league='NL', top_n=10)

# Use different model
rf_predictions = predict_2025_mvp(model_name='random_forest', top_n=5)
```

## Method 2: Manual Player Data

If you have a CSV file with player statistics, you can predict directly:

```bash
python src/predict_mvp.py path/to/players.csv
```

### Required CSV Format

Your CSV must include these columns:

**Required:**
- `Name` - Player name
- `Team` - Team abbreviation (NYY, LAD, etc.)
- `League` - AL or NL
- `player_type` - "Hitter" or "Pitcher"

**Recommended (for best predictions):**
- `WAR` - Wins Above Replacement
- `HR` - Home Runs (hitters)
- `RBI` - Runs Batted In (hitters)
- `AVG` - Batting Average (hitters)
- `ERA` - Earned Run Average (pitchers)
- `W` - Wins (pitchers)
- `SO` - Strikeouts
- Plus any other statistics from FanGraphs

The model will use whatever features are available and fill missing ones with 0.

### Example CSV

```csv
Name,Team,League,player_type,WAR,HR,RBI,AVG,OPS
Aaron Judge,NYY,AL,Hitter,8.5,45,120,.295,.950
Shohei Ohtani,LAD,NL,Hitter,9.2,50,125,.310,1.020
```

## Method 3: Python Script (Most Flexible)

Create your own prediction script:

```python
import pandas as pd
from src.predict_mvp import predict_mvp_candidates, load_trained_model

# Load current season data (your own method)
current_players = pd.read_csv('my_2025_data.csv')

# Make predictions
predictions = predict_mvp_candidates(
    current_players, 
    model_name='xgboost',
    top_n=10
)

# View results
print("\nTop MVP Candidates:")
print(predictions[['Name', 'Team', 'League', 'WAR', 'mvp_probability']])

# Get AL candidates
al_mvp = predictions[predictions['League'] == 'AL'].iloc[0]
print(f"\nAL MVP Prediction: {al_mvp['Name']} ({al_mvp['mvp_probability']:.2%})")

# Get NL candidates  
nl_mvp = predictions[predictions['League'] == 'NL'].iloc[0]
print(f"NL MVP Prediction: {nl_mvp['Name']} ({nl_mvp['mvp_probability']:.2%})")
```

## Understanding the Predictions

### MVP Probability
- **Range**: 0.0 to 1.0 (0% to 100%)
- **Interpretation**: 
  - >0.50 = Very strong MVP candidate
  - 0.20-0.50 = Solid MVP candidate
  - 0.10-0.20 = Potential top-5 finish
  - <0.10 = Unlikely MVP candidate

### Model Confidence
The model assigns probabilities based on:
1. **WAR and advanced metrics** (most important)
2. **Traditional stats** (HR, RBI, AVG, W, ERA)
3. **Team success** (team wins, playoff contention)
4. **League leader status** (leading league in key categories)
5. **Player type** (hitter vs pitcher differences)

## Real-World Example

Let's predict the 2024 MVP (which we know the answers to validate):

```python
from src.predict_mvp import predict_from_file

# If you had a file with 2024 mid-season stats
predictions = predict_from_file('data/2024_midseason_stats.csv')
```

## Tips for Best Results

1. **More stats = better predictions**: Include as many FanGraphs stats as possible
2. **Qualified players only**: Use players with sufficient playing time (400+ PA for hitters, 150+ IP for pitchers)
3. **Update regularly**: As the season progresses, updated stats will improve predictions
4. **Consider team context**: The model factors in team wins, but you should consider playoff races
5. **Multiple models**: Try different models (XGBoost, Random Forest) and compare results

## What Makes a Strong MVP Candidate?

Based on the model's feature importance:

### For Hitters:
- **L-WAR ≥ 7.0** - Essential
- **RAR ≥ 60** - Very important
- **SLG ≥ .550** - Strong indicator
- **Team wins ≥ 90** - Critical context
- **League leader** in HR, RBI, or AVG - Bonus

### For Pitchers:
- **WAR ≥ 8.0** - Exceptional season required
- **ERA < 2.50** - Dominant performance
- **SO ≥ 200** - Strikeout ace
- **Team wins ≥ 95** - Even more important for pitchers
- **20+ Wins** - Traditional benchmark still matters

## Limitations

⚠️ **Important Notes:**
- Model trained on historical data (1999-2024)
- Cannot predict media narratives or "storylines"
- Pitcher MVP predictions less reliable (only 2 in dataset)
- Assumes MVP voting patterns remain consistent
- 2020 data excluded (shortened season)

## Output Files

Predictions are saved to:
- `data/results/2025_mvp_predictions.csv` - Full predictions with probabilities
- Includes: Name, Team, League, key stats, MVP probability, predicted rank

## Need Help?

Common issues:
- **"No module named 'src'"**: Run from project root directory
- **"File not found"**: Check paths are relative to project root
- **Missing features**: Model fills missing columns with 0 automatically
- **Low probabilities**: Ensure players have significant playing time and stats

## Advanced Usage

### Compare Multiple Models

```python
from src.predict_mvp import predict_mvp_candidates

# Load current stats
current_players = pd.read_csv('2025_stats.csv')

# Compare all three models
for model in ['logistic_regression', 'random_forest', 'xgboost']:
    print(f"\n{model.upper()} Predictions:")
    preds = predict_mvp_candidates(current_players, model_name=model, top_n=5)
    print(preds[['Name', 'Team', 'mvp_probability']])
```

### Monitor MVP Race Over Time

```python
# Collect stats at different points in season
import datetime

date = datetime.date.today().strftime('%Y%m%d')

# Run prediction
predictions = predict_2025_mvp()

# Save with date
predictions.to_csv(f'mvp_predictions_{date}.csv', index=False)
```

---

**Ready to predict?** Run `python src/predict_mvp.py` to see who's leading the 2025 MVP race!

