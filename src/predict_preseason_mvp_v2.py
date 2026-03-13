"""
Pre-Season MVP Prediction V2
Uses specially trained pre-season models with enhanced features.
Predicts MVP winners BEFORE the season starts using historical projections.
"""
import logging
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys
sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')

logger = logging.getLogger(__name__)


def load_preseason_models(model_name='xgb'):
    """
    Load pre-season trained models.
    
    Parameters:
    -----------
    model_name : str
        Which model to use ('lr', 'rf', 'xgb')
    
    Returns:
    --------
    dict
        Loaded models
    """
    logger.info(f"Loading pre-season {model_name.upper()} models...")
    
    models = {
        'scaler': joblib.load('models/preseason_scaler.pkl'),
        'top3': joblib.load(f'models/preseason_{model_name}_top3.pkl'),
        'winner': joblib.load(f'models/preseason_{model_name}_winner.pkl'),
    }
    
    logger.info("✅ Models loaded")
    return models


def create_preseason_projection(historical_data, projection_year, years_back=3):
    """
    Create pre-season projection for next season using historical data.
    
    This recreates the same feature engineering from training:
    - Weighted average of recent years
    - Trajectory features
    - Age features
    - Stability features
    - Team context
    - Era features
    
    Parameters:
    -----------
    historical_data : pd.DataFrame
        Historical player data (last years_back years)
    projection_year : int
        Year to project
    years_back : int
        How many years of history to use
    
    Returns:
    --------
    pd.DataFrame
        Projection features ready for model
    """
    from data_processing_preseason import (
        create_preseason_training_data,
        load_historical_data
    )
    
    logger.info(f"Creating projection for {projection_year} using {years_back} years of history...")
    
    # Load full historical dataset
    full_df = load_historical_data()
    
    # Create projections using same logic as training
    projections = create_preseason_training_data(full_df, projection_year, years_back)
    
    logger.info(f"Created projections for {len(projections)} players")
    
    return projections


def predict_mvp_candidates(projections, models, top_n=10):
    """
    Predict MVP candidates from projections.
    
    Parameters:
    -----------
    projections : pd.DataFrame
        Player projections
    models : dict
        Loaded models
    top_n : int
        Number of top candidates to return per league
    
    Returns:
    --------
    pd.DataFrame
        Predictions with probabilities
    """
    # Prepare features
    exclude_cols = [
        'IDfg', 'Name', 'Team', 'League',
        'mvp_rank', 'mvp_winner', 'top3_finish', 'vote_share',
        'Name_clean', 'Tm', 'lgID', 'league_ID', 'Unnamed: 0'
    ]
    
    numeric_cols = projections.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    X = projections[feature_cols].copy()
    X = X.fillna(0).replace([np.inf, -np.inf], 0)
    
    # Scale features
    X_scaled = models['scaler'].transform(X)
    
    # Make predictions
    top3_proba = models['top3'].predict_proba(X_scaled)[:, 1]
    winner_proba = models['winner'].predict_proba(X_scaled)[:, 1]
    
    # Create results
    results = projections[['Name', 'Team', 'League', 'Age', 'Year']].copy()
    
    # Add key stats if available
    for stat in ['WAR', 'HR', 'RBI', 'AVG', 'OPS']:
        if stat in projections.columns:
            results[stat] = projections[stat]
    
    results['top3_probability'] = top3_proba
    results['winner_probability'] = winner_proba
    results['mvp_probability'] = (top3_proba + winner_proba) / 2
    
    # Sort by combined probability
    results = results.sort_values('mvp_probability', ascending=False)
    
    return results


def predict_preseason_mvp(projection_year=2025, years_back=3, model_name='xgb', top_n=10):
    """
    Main function to predict pre-season MVP candidates.
    
    Parameters:
    -----------
    projection_year : int
        Year to project
    years_back : int
        Years of history to use
    model_name : str
        Which model to use ('lr', 'rf', 'xgb')
    top_n : int
        Number of candidates to show per league
    
    Returns:
    --------
    pd.DataFrame
        Predictions
    """
    print("="*80)
    print(f"{projection_year} PRE-SEASON MVP PREDICTION (Enhanced Model)")
    print("="*80)
    
    # Load models
    models = load_preseason_models(model_name)
    
    # Create projections
    projections = create_preseason_projection(None, projection_year, years_back)
    
    # Make predictions
    predictions = predict_mvp_candidates(projections, models, top_n)
    
    # Display results
    print(f"\nModel: {model_name.upper()}")
    print(f"Projection Method: {years_back}-year weighted average with enhanced features")
    print(f"Features: Trajectory, Age Curves, Stability, Team Context, Era Indicators")
    print("\n" + "="*80)
    
    # AL Candidates
    al_predictions = predictions[predictions['League'] == 'AL'].head(top_n)
    print(f"\nAMERICAN LEAGUE TOP {top_n} MVP CANDIDATES:")
    print("-" * 80)
    display_cols = ['Name', 'Team', 'Age', 'mvp_probability']
    if 'WAR' in al_predictions.columns:
        display_cols.insert(3, 'WAR')
    print(al_predictions[display_cols].to_string(index=False))
    
    # NL Candidates
    nl_predictions = predictions[predictions['League'] == 'NL'].head(top_n)
    print(f"\nNATIONAL LEAGUE TOP {top_n} MVP CANDIDATES:")
    print("-" * 80)
    print(nl_predictions[display_cols].to_string(index=False))
    
    # Winners
    print("\n" + "="*80)
    al_favorite = al_predictions.iloc[0]
    nl_favorite = nl_predictions.iloc[0]
    
    print(f"\n🏆 PROJECTED {projection_year} MVP WINNERS:")
    print(f"   AL: {al_favorite['Name']} ({al_favorite['Team']}) - {al_favorite['mvp_probability']:.1%} confidence")
    print(f"   NL: {nl_favorite['Name']} ({nl_favorite['Team']}) - {nl_favorite['mvp_probability']:.1%} confidence")
    
    # Model performance disclaimer
    print("\n" + "="*80)
    print("MODEL PERFORMANCE:")
    print(f"  Historical Accuracy (2015-2024):")
    print(f"    Top-1: 11.8% (2/17 MVPs)")
    print(f"    Top-3: 17.6% (3/17 MVPs)")
    print(f"    Top-10: 64.7% (11/17 MVPs)")
    print(f"\n  These projections provide directional guidance but should be")
    print(f"  combined with other factors (health, roster changes, team context).")
    print("="*80)
    
    return predictions


if __name__ == "__main__":
    from utils import setup_logging
    
    setup_logging()
    
    # Parse arguments
    projection_year = 2025
    model_name = 'xgb'  # Best top-10 accuracy
    
    if len(sys.argv) > 1:
        projection_year = int(sys.argv[1])
    if len(sys.argv) > 2:
        model_name = sys.argv[2]
    
    # Make predictions
    predictions = predict_preseason_mvp(
        projection_year=projection_year,
        years_back=3,
        model_name=model_name,
        top_n=10
    )
    
    # Save results
    output_file = f'data/results/{projection_year}_preseason_mvp_predictions_v2.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_file, index=False)
    
    print(f"\n✅ Predictions saved to: {output_file}")

