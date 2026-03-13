"""
MVP Prediction Tool for Current Season
Predicts MVP candidates based on current or projected statistics.
"""
import logging
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

logger = logging.getLogger(__name__)


def load_trained_model(model_name='xgboost'):
    """
    Load a trained model and scaler.
    
    Parameters:
    -----------
    model_name : str
        Name of model to load ('xgboost', 'random_forest', 'logistic_regression')
    
    Returns:
    --------
    tuple
        (model, scaler)
    """
    model_path = f'models/{model_name}.pkl'
    scaler_path = 'models/scaler.pkl'
    
    logger.info(f"Loading model from {model_path}")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    return model, scaler


def get_feature_columns():
    """
    Get the list of feature columns used in training.
    Must match the columns used during model training.
    """
    # Load the scaler to get exact feature names from training
    scaler = joblib.load('models/scaler.pkl')
    
    # Get feature names from the scaler
    if hasattr(scaler, 'feature_names_in_'):
        feature_cols = scaler.feature_names_in_.tolist()
    else:
        # Fallback: load from processed data
        sample_df = pd.read_csv('data/processed/mvp_dataset.csv', nrows=1)
        
        # Exclude non-feature columns
        exclude_cols = [
            'IDfg', 'Name', 'Team', 'Year', 'League', 
            'mvp_rank', 'mvp_winner', 'top3_finish', 'vote_share',
            'Name_clean', 'Tm', 'lgID', 'league_ID', 'Dol', 'Dollars'
        ]
        
        numeric_cols = sample_df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    return feature_cols


def predict_mvp_candidates(current_stats, model_name='xgboost', top_n=10):
    """
    Predict MVP candidates from current season statistics.
    
    Parameters:
    -----------
    current_stats : pd.DataFrame
        DataFrame with current season player statistics
        Must include: Name, Team, League, player_type, and all model features
    model_name : str
        Which trained model to use
    top_n : int
        Number of top candidates to return
    
    Returns:
    --------
    pd.DataFrame
        Top N MVP candidates with probabilities
    """
    logger.info(f"Predicting MVP candidates using {model_name} model")
    
    # Load model and scaler
    model, scaler = load_trained_model(model_name)
    
    # Get feature columns
    feature_cols = get_feature_columns()
    
    # Prepare features
    logger.info(f"Preparing {len(current_stats)} players for prediction")
    
    # Ensure all feature columns exist
    missing_cols = [col for col in feature_cols if col not in current_stats.columns]
    if missing_cols:
        logger.warning(f"Missing {len(missing_cols)} feature columns, filling with 0")
        for col in missing_cols:
            current_stats[col] = 0
    
    # Select and order features
    X = current_stats[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Make predictions
    probabilities = model.predict_proba(X_scaled)[:, 1]
    
    # Create results dataframe
    results = current_stats[['Name', 'Team', 'League', 'player_type']].copy()
    
    # Add key stats if available
    for stat in ['WAR', 'HR', 'RBI', 'AVG', 'ERA', 'W', 'SO']:
        if stat in current_stats.columns:
            results[stat] = current_stats[stat]
    
    results['mvp_probability'] = probabilities
    results['mvp_rank_predicted'] = results['mvp_probability'].rank(ascending=False)
    
    # Sort by probability
    results = results.sort_values('mvp_probability', ascending=False)
    
    logger.info(f"Top candidate: {results.iloc[0]['Name']} ({results.iloc[0]['mvp_probability']:.4f})")
    
    return results.head(top_n)


def collect_2025_stats():
    """
    Collect current 2025 season statistics using pybaseball.
    
    Returns:
    --------
    pd.DataFrame
        Combined hitter and pitcher stats for 2025
    """
    from data_collection import collect_hitter_stats, collect_pitcher_stats
    from data_processing import standardize_team_names, infer_league_from_team
    
    logger.info("Collecting 2025 season statistics...")
    
    # Collect current season data
    hitters = collect_hitter_stats(2025, 2025, min_pa=200)  # Lower threshold for in-season
    pitchers = collect_pitcher_stats(2025, 2025, min_ip=80)  # Lower threshold for in-season
    
    # Add Year and League
    if not hitters.empty:
        if 'Season' in hitters.columns and 'Year' not in hitters.columns:
            hitters['Year'] = hitters['Season']
        if 'Year' not in hitters.columns:
            hitters['Year'] = 2025
        hitters = standardize_team_names(hitters)
        hitters['League'] = hitters['Team'].apply(infer_league_from_team)
        hitters['player_type'] = 'Hitter'
    
    if not pitchers.empty:
        if 'Season' in pitchers.columns and 'Year' not in pitchers.columns:
            pitchers['Year'] = pitchers['Season']
        if 'Year' not in pitchers.columns:
            pitchers['Year'] = 2025
        pitchers = standardize_team_names(pitchers)
        pitchers['League'] = pitchers['Team'].apply(infer_league_from_team)
        pitchers['player_type'] = 'Pitcher'
    
    # Combine
    all_players = pd.concat([hitters, pitchers], ignore_index=True, sort=False)
    
    logger.info(f"Collected stats for {len(all_players)} players in 2025")
    
    return all_players


def predict_2025_mvp(model_name='xgboost', league=None, top_n=10):
    """
    Predict 2025 MVP candidates.
    
    Parameters:
    -----------
    model_name : str
        Which model to use
    league : str or None
        Filter by league ('AL' or 'NL'), or None for both
    top_n : int
        Number of top candidates to show
    
    Returns:
    --------
    pd.DataFrame
        Top MVP candidates for 2025
    """
    logger.info("="*60)
    logger.info("2025 MVP PREDICTION")
    logger.info("="*60)
    
    # Collect current 2025 stats
    current_stats = collect_2025_stats()
    
    # Filter by league if specified
    if league:
        current_stats = current_stats[current_stats['League'] == league]
        logger.info(f"Filtering to {league} only")
    
    # Make predictions
    predictions = predict_mvp_candidates(current_stats, model_name, top_n * 2)
    
    # Show top candidates by league
    if league is None:
        logger.info("\n" + "="*60)
        logger.info("AMERICAN LEAGUE MVP CANDIDATES")
        logger.info("="*60)
        al_predictions = predictions[predictions['League'] == 'AL'].head(top_n)
        print("\n", al_predictions.to_string(index=False))
        
        logger.info("\n" + "="*60)
        logger.info("NATIONAL LEAGUE MVP CANDIDATES")
        logger.info("="*60)
        nl_predictions = predictions[predictions['League'] == 'NL'].head(top_n)
        print("\n", nl_predictions.to_string(index=False))
    else:
        logger.info(f"\n{league} MVP CANDIDATES:")
        print("\n", predictions.head(top_n).to_string(index=False))
    
    return predictions


def predict_from_file(filepath, model_name='xgboost', top_n=10):
    """
    Predict MVP from a CSV file with player statistics.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file with player stats
    model_name : str
        Which model to use
    top_n : int
        Number of candidates to return
    
    Returns:
    --------
    pd.DataFrame
        Top MVP candidates
    """
    logger.info(f"Loading player data from {filepath}")
    current_stats = pd.read_csv(filepath)
    
    logger.info(f"Loaded {len(current_stats)} players")
    
    predictions = predict_mvp_candidates(current_stats, model_name, top_n)
    
    print("\n" + "="*60)
    print("MVP PREDICTIONS")
    print("="*60)
    print(predictions.to_string(index=False))
    
    return predictions


if __name__ == "__main__":
    from utils import setup_logging
    
    setup_logging()
    
    # Check command line arguments
    if len(sys.argv) > 1:
        # Predict from file
        filepath = sys.argv[1]
        predictions = predict_from_file(filepath)
    else:
        # Collect current 2025 data and predict
        predictions = predict_2025_mvp()
    
    # Save predictions
    output_file = 'data/results/2025_mvp_predictions.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_file, index=False)
    logger.info(f"\nSaved predictions to {output_file}")

