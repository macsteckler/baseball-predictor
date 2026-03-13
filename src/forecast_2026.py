"""
Forecast 2026 MVP using 2025 season data + ensemble model
"""
import sys
sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')

import pandas as pd
import numpy as np
from ensemble_prediction import load_preseason_models

print("="*80)
print("2026 MVP FORECAST")
print("Using 2025 season data (just collected)")
print("="*80)

# Load 2025 performance data
print("\nLoading 2025 season data...")
hitters = pd.read_csv('data/processed/hitters_processed.csv')
hitters_2025 = hitters[hitters['Year'] == 2025].copy()
print(f"Found {len(hitters_2025)} players from 2025")

# Load historical data for trajectory features (2022-2025)
print("\nLoading historical data for projections...")
historical_data = hitters[hitters['Year'].isin([2022, 2023, 2024, 2025])].copy()

# Create 2026 projections
print("\nGenerating 2026 projections...")
projections_2026 = []

for _, player_2025 in hitters_2025.iterrows():
    player_name = player_2025['Name']
    player_league = player_2025['League']
    
    # Get player's historical data
    player_history = historical_data[historical_data['Name'] == player_name].copy()
    
    if len(player_history) < 1:
        continue
    
    # Sort by year
    player_history = player_history.sort_values('Year')
    
    # Calculate 3-year weighted average (most recent year weighted more)
    if len(player_history) >= 3:
        recent_3 = player_history.tail(3)
        weights = [0.2, 0.3, 0.5]  # 2023, 2024, 2025
    elif len(player_history) == 2:
        recent_3 = player_history.tail(2)
        weights = [0.4, 0.6]  # 2024, 2025
    else:
        recent_3 = player_history
        weights = [1.0]  # Just 2025
    
    # Calculate weighted average for numeric columns
    numeric_cols = recent_3.select_dtypes(include=[np.number]).columns
    exclude_cols = ['Year', 'Age']
    stat_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    projection = {}
    projection['Name'] = player_name
    projection['League'] = player_league
    projection['Team'] = player_2025['Team']
    projection['Age'] = player_2025['Age'] + 1  # Age in 2026
    projection['Year'] = 2025  # Base year for projection
    
    # Weighted average of stats
    for col in stat_cols:
        if col in recent_3.columns:
            values = recent_3[col].values
            if len(values) == len(weights):
                projection[col] = np.average(values, weights=weights)
            else:
                projection[col] = values.mean()
    
    # Add trajectory features (YoY changes, trends)
    if len(player_history) >= 2:
        # Calculate year-over-year changes
        for col in ['WAR', 'HR', 'RBI', 'OPS']:
            if col in player_history.columns:
                recent_vals = player_history[col].tail(2).values
                if len(recent_vals) == 2 and not np.isnan(recent_vals).any():
                    projection[f'{col}_yoy_change'] = recent_vals[1] - recent_vals[0]
                    projection[f'{col}_slope'] = (recent_vals[1] - recent_vals[0])
                else:
                    projection[f'{col}_yoy_change'] = 0
                    projection[f'{col}_slope'] = 0
    
    # Age curve adjustment
    age = projection['Age']
    if age <= 27:
        projection['peak_age_factor'] = 1.05  # Still improving
    elif age <= 30:
        projection['peak_age_factor'] = 1.0  # Peak years
    elif age <= 33:
        projection['peak_age_factor'] = 0.97  # Slight decline
    else:
        projection['peak_age_factor'] = 0.93  # Decline
    
    # Career stage
    if age <= 25:
        projection['career_stage'] = 1  # Rising
    elif age <= 32:
        projection['career_stage'] = 2  # Peak
    else:
        projection['career_stage'] = 3  # Veteran
    
    # Stability (variance in performance)
    if len(player_history) >= 2:
        war_values = player_history['WAR'].values
        projection['war_variance'] = np.var(war_values) if len(war_values) > 1 else 0
        projection['war_consistency'] = 1 / (1 + projection['war_variance'])
    else:
        projection['war_variance'] = 0
        projection['war_consistency'] = 0.5
    
    # Team context
    if 'team_wins' in player_2025:
        projection['team_wins'] = player_2025['team_wins']
    else:
        projection['team_wins'] = 81  # League average
    
    projections_2026.append(projection)

# Create DataFrame
projections_df = pd.DataFrame(projections_2026)
print(f"Created projections for {len(projections_df)} players")

# Now apply the ensemble model
print("\nApplying ensemble model...")
from ensemble_prediction import simple_baseline_probability, model_probability

try:
    models = load_preseason_models()
    
    # Get baseline probabilities
    baseline_results = simple_baseline_probability(projections_df)
    
    # Get model probabilities
    model_results = model_probability(projections_df, models)
    
    # Merge
    predictions = baseline_results.merge(
        model_results[['Name', 'League', 'model_proba']],
        on=['Name', 'League'],
        how='inner'
    )
    
    # Create ensemble
    predictions['baseline_proba'] = predictions['baseline_proba'].fillna(0)
    predictions['model_proba'] = predictions['model_proba'].fillna(0)
    predictions['ensemble_proba'] = (
        0.5 * predictions['baseline_proba'] + 
        0.5 * predictions['model_proba']
    )
    
    # Add stats for display
    for stat in ['WAR', 'HR', 'RBI', 'AVG', 'OPS', 'Age']:
        if stat in projections_df.columns:
            stat_dict = projections_df.set_index(['Name', 'League'])[stat].to_dict()
            predictions[stat] = predictions.apply(
                lambda r: stat_dict.get((r['Name'], r['League']), np.nan), axis=1
            )
    
    # Sort by probability
    predictions = predictions.sort_values('ensemble_proba', ascending=False)
    
    print("\n" + "="*80)
    print("2026 MVP PREDICTIONS")
    print("Based on 2023-2025 performance with ensemble model")
    print("="*80)
    
    for league in ['AL', 'NL']:
        league_preds = predictions[predictions['League'] == league].head(10)
        
        print(f"\n{league} MVP Candidates:")
        print("-" * 80)
        print(f"{'Rank':<6} {'Player':<25} {'Team':<6} {'Prob':<8} {'WAR':<8} {'HR':<6} {'RBI':<6} {'Age':<5}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(league_preds.iterrows(), 1):
            name = row['Name'][:24]
            team = str(row.get('Team', '?'))[:5]
            prob = f"{row['ensemble_proba']:.1%}"
            war = f"{row.get('WAR', 0):.1f}" if not pd.isna(row.get('WAR')) else '?'
            hr = f"{int(row.get('HR', 0))}" if not pd.isna(row.get('HR')) else '?'
            rbi = f"{int(row.get('RBI', 0))}" if not pd.isna(row.get('RBI')) else '?'
            age = f"{int(row.get('Age', 0))}" if not pd.isna(row.get('Age')) else '?'
            
            print(f"{i:<6} {name:<25} {team:<6} {prob:<8} {war:<8} {hr:<6} {rbi:<6} {age:<5}")
    
    # Save
    output_file = 'data/results/2026_mvp_predictions.csv'
    predictions.to_csv(output_file, index=False)
    
    print("\n" + "="*80)
    print(f"✅ Saved full predictions to: {output_file}")
    print("="*80)
    
except Exception as e:
    print(f"\n❌ Error applying ensemble model: {e}")
    print("\nFalling back to simple WAR-based ranking...")
    
    # Simple ranking by projected WAR
    projections_df = projections_df.sort_values('WAR', ascending=False)
    
    print("\n" + "="*80)
    print("2026 MVP PREDICTIONS (Simple WAR-based)")
    print("="*80)
    
    for league in ['AL', 'NL']:
        league_proj = projections_df[projections_df['League'] == league].head(10)
        
        print(f"\n{league} MVP Candidates:")
        print("-" * 80)
        print(f"{'Rank':<6} {'Player':<25} {'Team':<6} {'WAR':<8} {'HR':<6} {'RBI':<6} {'Age':<5}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(league_proj.iterrows(), 1):
            name = row['Name'][:24]
            team = str(row.get('Team', '?'))[:5]
            war = f"{row.get('WAR', 0):.1f}" if not pd.isna(row.get('WAR')) else '?'
            hr = f"{int(row.get('HR', 0))}" if not pd.isna(row.get('HR')) else '?'
            rbi = f"{int(row.get('RBI', 0))}" if not pd.isna(row.get('RBI')) else '?'
            age = f"{int(row.get('Age', 0))}" if not pd.isna(row.get('Age')) else '?'
            
            print(f"{i:<6} {name:<25} {team:<6} {war:<8} {hr:<6} {rbi:<6} {age:<5}")
    
    # Save
    output_file = 'data/results/2026_mvp_predictions_simple.csv'
    projections_df.to_csv(output_file, index=False)
    
    print("\n" + "="*80)
    print(f"✅ Saved projections to: {output_file}")
    print("="*80)

