"""
Ensemble Pre-Season MVP Prediction
Combines simple 3-year average method with trained ML models.

Strategy: Weighted ensemble of baseline + model predictions
"""
import logging
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_preseason_models():
    """Load trained pre-season models."""
    return {
        'scaler': joblib.load('models/preseason_scaler.pkl'),
        'top3': joblib.load('models/preseason_xgb_top3.pkl'),
    }


def prepare_features(df):
    """Prepare feature matrix from DataFrame."""
    exclude_cols = [
        'IDfg', 'Name', 'Team', 'League',
        'mvp_rank', 'mvp_winner', 'top3_finish', 'vote_share',
        'Name_clean', 'Tm', 'lgID', 'league_ID', 'Unnamed: 0'
    ]
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    df_clean = df[feature_cols].copy()
    df_clean = df_clean.fillna(0).replace([np.inf, -np.inf], 0)
    
    return df_clean


def simple_baseline_probability(df_year):
    """
    Calculate baseline probabilities using simple 3-year average method.
    
    Uses the same logic as the original baseline that achieved 17% accuracy:
    - 3-year weighted average of WAR
    - Age adjustment
    - Team wins adjustment
    
    Returns probability based on rank within league.
    """
    results = df_year[['Name', 'Team', 'League', 'Year']].copy()
    
    # Simple scoring: WAR is the primary metric for baseline
    if 'WAR' in df_year.columns:
        results['baseline_score'] = df_year['WAR']
    else:
        # Fallback to other metrics
        results['baseline_score'] = 0
        if 'Off' in df_year.columns:
            results['baseline_score'] += df_year['Off'] * 0.1
    
    # Age adjustment (slight boost for prime age)
    if 'Age' in df_year.columns:
        age_factor = df_year['Age'].apply(lambda x: 1.0 if pd.isna(x) else (
            1.05 if x <= 28 else 0.95 if x > 32 else 1.0
        ))
        results['baseline_score'] *= age_factor
    
    # Team wins adjustment
    if 'team_wins' in df_year.columns:
        team_factor = (df_year['team_wins'] - 81) / 81 * 0.1 + 1.0
        results['baseline_score'] *= team_factor
    
    # Convert to probability based on rank within league
    for league in ['AL', 'NL']:
        league_mask = results['League'] == league
        if league_mask.sum() > 0:
            # Rank players within league
            ranks = results.loc[league_mask, 'baseline_score'].rank(ascending=False, method='min')
            
            # Convert rank to probability (exponential decay)
            # Top player gets ~0.3, 2nd gets ~0.2, 3rd gets ~0.15, etc.
            probabilities = np.exp(-0.3 * (ranks - 1))
            probabilities = probabilities / probabilities.sum()  # Normalize
            
            results.loc[league_mask, 'baseline_proba'] = probabilities
    
    return results


def model_probability(df_year, models):
    """Calculate probabilities using trained ML model."""
    X = prepare_features(df_year)
    X_scaled = models['scaler'].transform(X)
    
    proba = models['top3'].predict_proba(X_scaled)[:, 1]
    
    results = df_year[['Name', 'Team', 'League', 'Year']].copy()
    results['model_proba'] = proba
    
    return results


def ensemble_prediction(df_year, models, weight_baseline=0.7):
    """
    Create ensemble prediction combining baseline and model.
    
    Parameters:
    -----------
    df_year : pd.DataFrame
        Data for one year
    models : dict
        Trained models
    weight_baseline : float
        Weight for baseline method (0-1), model gets (1-weight_baseline)
    
    Returns:
    --------
    pd.DataFrame
        Combined predictions
    """
    # Get baseline probabilities
    baseline_results = simple_baseline_probability(df_year)
    
    # Get model probabilities
    model_results = model_probability(df_year, models)
    
    # Merge on Name and League to ensure proper alignment
    results = baseline_results.merge(
        model_results[['Name', 'League', 'model_proba']],
        on=['Name', 'League'],
        how='inner'  # Use inner join to keep only matching rows
    )
    
    # Fill any missing model probabilities with 0
    results['model_proba'] = results['model_proba'].fillna(0)
    
    # Ensemble
    results['ensemble_proba'] = (
        weight_baseline * results['baseline_proba'] + 
        (1 - weight_baseline) * results['model_proba']
    )
    
    # Add actual labels if available - merge from df_year
    if 'top3_finish' in df_year.columns:
        # Merge labels by Name and League
        labels = df_year[['Name', 'League', 'top3_finish', 'mvp_winner']].copy()
        results = results.merge(labels, on=['Name', 'League'], how='left')
        results['actual_top3'] = results['top3_finish'].fillna(0)
        results['actual_mvp'] = results['mvp_winner'].fillna(0)
    
    return results


def validate_ensemble(start_year=2015, end_year=2024, weight_baseline=0.7):
    """
    Validate ensemble approach on historical data.
    
    Parameters:
    -----------
    start_year : int
        Start year for validation
    end_year : int
        End year for validation  
    weight_baseline : float
        Weight for baseline in ensemble
    
    Returns:
    --------
    dict
        Validation results
    """
    logger.info("="*80)
    logger.info(f"ENSEMBLE VALIDATION: {start_year}-{end_year}")
    logger.info(f"Weights: {weight_baseline:.0%} baseline + {1-weight_baseline:.0%} model")
    logger.info("="*80)
    
    # Load data and models
    df = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    df_val = df[(df['Year'] >= start_year) & (df['Year'] <= end_year)].copy()
    models = load_preseason_models()
    
    year_results = []
    
    for year in range(start_year, end_year + 1):
        df_year = df_val[df_val['Year'] == year].copy()
        
        if len(df_year) == 0:
            logger.warning(f"No data for {year}")
            continue
        
        # Get ensemble predictions
        predictions = ensemble_prediction(df_year, models, weight_baseline)
        
        # Sort by ensemble probability
        predictions = predictions.sort_values('ensemble_proba', ascending=False)
        
        # Get actual top-3 finishers
        actual_top3 = predictions[predictions['actual_top3'] == 1] if 'actual_top3' in predictions.columns else pd.DataFrame()
        
        # Check accuracy for each league
        result = {'year': year}
        
        for league in ['AL', 'NL']:
            league_preds = predictions[predictions['League'] == league].head(10)
            league_actual = actual_top3[actual_top3['League'] == league]
            
            if len(league_actual) > 0:
                # Count how many actual top-3 finishers we predicted in top-K
                actual_names = set(league_actual['Name'].values)
                
                for k in [1, 3, 5, 10]:
                    top_k_names = set(league_preds.head(k)['Name'].values)
                    hits = len(actual_names & top_k_names)
                    result[f'{league.lower()}_top{k}_hits'] = hits
                    result[f'{league.lower()}_total'] = len(actual_names)
        
        year_results.append(result)
        
        # Log year result
        if 'al_top1_hits' in result:
            logger.info(f"\n{year}:")
            logger.info(f"  AL: {result.get('al_top1_hits', 0)}/{result.get('al_total', 0)} in top-1, "
                       f"{result.get('al_top3_hits', 0)}/{result.get('al_total', 0)} in top-3")
            logger.info(f"  NL: {result.get('nl_top1_hits', 0)}/{result.get('nl_total', 0)} in top-1, "
                       f"{result.get('nl_top3_hits', 0)}/{result.get('nl_total', 0)} in top-3")
    
    # Calculate overall accuracy
    results_df = pd.DataFrame(year_results)
    
    # Sum hits across all years
    total_top3 = results_df[['al_total', 'nl_total']].sum().sum()
    
    accuracy_summary = {
        'method': 'Ensemble',
        'weight_baseline': weight_baseline,
        'years': f'{start_year}-{end_year}',
        'total_top3': int(total_top3)
    }
    
    for k in [1, 3, 5, 10]:
        total_hits = (
            results_df[f'al_top{k}_hits'].sum() + 
            results_df[f'nl_top{k}_hits'].sum()
        )
        accuracy = total_hits / total_top3 if total_top3 > 0 else 0
        accuracy_summary[f'top{k}_accuracy'] = accuracy
        accuracy_summary[f'top{k}_hits'] = int(total_hits)
    
    logger.info("\n" + "="*80)
    logger.info("ENSEMBLE SUMMARY")
    logger.info("="*80)
    logger.info(f"Total top-3 finishers: {total_top3}")
    logger.info(f"Top-1 Accuracy: {accuracy_summary['top1_accuracy']:.2%} ({accuracy_summary['top1_hits']}/{total_top3})")
    logger.info(f"Top-3 Accuracy: {accuracy_summary['top3_accuracy']:.2%} ({accuracy_summary['top3_hits']}/{total_top3})")
    logger.info(f"Top-5 Accuracy: {accuracy_summary['top5_accuracy']:.2%} ({accuracy_summary['top5_hits']}/{total_top3})")
    logger.info(f"Top-10 Accuracy: {accuracy_summary['top10_accuracy']:.2%} ({accuracy_summary['top10_hits']}/{total_top3})")
    
    return {
        'summary': accuracy_summary,
        'year_results': results_df
    }


def compare_ensemble_weights(start_year=2015, end_year=2024):
    """
    Test different ensemble weights to find optimal combination.
    
    Tests weights from 0% to 100% baseline in 10% increments.
    """
    logger.info("="*80)
    logger.info("COMPARING ENSEMBLE WEIGHTS")
    logger.info("="*80)
    
    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    all_results = []
    
    for weight in weights:
        logger.info(f"\nTesting weight {weight:.0%} baseline...")
        results = validate_ensemble(start_year, end_year, weight_baseline=weight)
        all_results.append(results['summary'])
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(all_results)
    
    logger.info("\n" + "="*80)
    logger.info("WEIGHT COMPARISON SUMMARY")
    logger.info("="*80)
    logger.info("\n" + comparison_df[['weight_baseline', 'top1_accuracy', 'top3_accuracy', 'top5_accuracy', 'top10_accuracy']].to_string(index=False))
    
    # Find best weight
    best_row = comparison_df.loc[comparison_df['top1_accuracy'].idxmax()]
    logger.info(f"\n✅ BEST WEIGHT: {best_row['weight_baseline']:.0%} baseline")
    logger.info(f"   Top-1 Accuracy: {best_row['top1_accuracy']:.2%}")
    logger.info(f"   Top-3 Accuracy: {best_row['top3_accuracy']:.2%}")
    
    # Save results
    Path('data/results').mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv('data/results/ensemble_weight_comparison.csv', index=False)
    logger.info(f"\n💾 Saved to data/results/ensemble_weight_comparison.csv")
    
    return comparison_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Compare different ensemble weights
    comparison = compare_ensemble_weights(2015, 2024)
    
    print("\n✅ Ensemble validation complete!")

