"""
Validate Pre-Season MVP Prediction Models
Tests the pre-season models on historical data (2015-2024) to measure accuracy.
Compares results to baseline (17% accuracy from simple 3-year average method).
"""
import logging
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_preseason_models():
    """
    Load all trained pre-season models.
    
    Returns:
    --------
    dict
        Dictionary of loaded models
    """
    logger.info("Loading pre-season models...")
    
    models = {
        'scaler': joblib.load('models/preseason_scaler.pkl'),
        'lr_top3': joblib.load('models/preseason_lr_top3.pkl'),
        'rf_top3': joblib.load('models/preseason_rf_top3.pkl'),
        'xgb_top3': joblib.load('models/preseason_xgb_top3.pkl'),
        'lr_winner': joblib.load('models/preseason_lr_winner.pkl'),
        'rf_winner': joblib.load('models/preseason_rf_winner.pkl'),
        'xgb_winner': joblib.load('models/preseason_xgb_winner.pkl'),
    }
    
    logger.info("✅ Loaded all models successfully")
    return models


def load_preseason_data():
    """
    Load pre-season dataset.
    
    Returns:
    --------
    pd.DataFrame
        Pre-season dataset
    """
    df = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    logger.info(f"Loaded {len(df)} projections from {df['Year'].min()}-{df['Year'].max()}")
    return df


def prepare_features(df):
    """
    Prepare feature matrix from DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Pre-season data
    
    Returns:
    --------
    pd.DataFrame
        Feature matrix
    """
    # Exclude non-feature columns
    exclude_cols = [
        'IDfg', 'Name', 'Team', 'League',
        'mvp_rank', 'mvp_winner', 'top3_finish', 'vote_share',
        'Name_clean', 'Tm', 'lgID', 'league_ID', 'Unnamed: 0'
    ]
    
    # Get all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove excluded columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    # Handle missing values
    df_clean = df[feature_cols].copy()
    df_clean = df_clean.fillna(0)
    df_clean = df_clean.replace([np.inf, -np.inf], 0)
    
    return df_clean


def predict_mvp_for_year(df_year, models, model_name='xgb'):
    """
    Predict MVP for a specific year using pre-season model.
    
    Parameters:
    -----------
    df_year : pd.DataFrame
        Data for one year
    models : dict
        Dictionary of trained models
    model_name : str
        Which model to use ('lr', 'rf', 'xgb')
    
    Returns:
    --------
    pd.DataFrame
        Predictions with probabilities
    """
    # Prepare features
    X = prepare_features(df_year)
    
    # Scale features
    X_scaled = models['scaler'].transform(X)
    
    # Get models
    top3_model = models[f'{model_name}_top3']
    winner_model = models[f'{model_name}_winner']
    
    # Make predictions
    top3_proba = top3_model.predict_proba(X_scaled)[:, 1]
    winner_proba = winner_model.predict_proba(X_scaled)[:, 1]
    
    # Create results DataFrame
    results = df_year[['Name', 'Team', 'League', 'mvp_winner', 'mvp_rank']].copy()
    results['top3_proba'] = top3_proba
    results['winner_proba'] = winner_proba
    
    # Combined probability (average of top3 and winner)
    results['combined_proba'] = (top3_proba + winner_proba) / 2
    
    # Sort by combined probability
    results = results.sort_values('combined_proba', ascending=False)
    
    return results


def validate_year(year, df, models, model_name='xgb'):
    """
    Validate model predictions for a specific year.
    
    Parameters:
    -----------
    year : int
        Year to validate
    df : pd.DataFrame
        Full dataset
    models : dict
        Trained models
    model_name : str
        Which model to use
    
    Returns:
    --------
    dict
        Validation results
    """
    # Get data for this year
    df_year = df[df['Year'] == year].copy()
    
    if len(df_year) == 0:
        logger.warning(f"No data for {year}")
        return None
    
    # Make predictions
    predictions = predict_mvp_for_year(df_year, models, model_name)
    
    # Get actual MVP winners (AL and NL)
    actual_winners = predictions[predictions['mvp_winner'] == 1]
    
    results = {
        'year': year,
        'total_players': len(predictions),
        'actual_winners': len(actual_winners)
    }
    
    # Check if we predicted the winners correctly
    al_predictions = predictions[predictions['League'] == 'AL'].head(10)
    nl_predictions = predictions[predictions['League'] == 'NL'].head(10)
    
    al_actual = actual_winners[actual_winners['League'] == 'AL']
    nl_actual = actual_winners[actual_winners['League'] == 'NL']
    
    # AL winner prediction
    if len(al_actual) > 0:
        al_winner_name = al_actual.iloc[0]['Name']
        al_winner_rank = None
        for idx, row in al_predictions.iterrows():
            if row['Name'] == al_winner_name:
                al_winner_rank = list(al_predictions.index).index(idx) + 1
                break
        
        results['al_winner'] = al_winner_name
        results['al_winner_pred_rank'] = al_winner_rank if al_winner_rank else 99
        results['al_top1'] = 1 if al_winner_rank == 1 else 0
        results['al_top3'] = 1 if al_winner_rank and al_winner_rank <= 3 else 0
        results['al_top5'] = 1 if al_winner_rank and al_winner_rank <= 5 else 0
        results['al_top10'] = 1 if al_winner_rank and al_winner_rank <= 10 else 0
    else:
        results['al_winner'] = None
        results['al_winner_pred_rank'] = 0
        results['al_top1'] = 0
        results['al_top3'] = 0
        results['al_top5'] = 0
        results['al_top10'] = 0
    
    # NL winner prediction
    if len(nl_actual) > 0:
        nl_winner_name = nl_actual.iloc[0]['Name']
        nl_winner_rank = None
        for idx, row in nl_predictions.iterrows():
            if row['Name'] == nl_winner_name:
                nl_winner_rank = list(nl_predictions.index).index(idx) + 1
                break
        
        results['nl_winner'] = nl_winner_name
        results['nl_winner_pred_rank'] = nl_winner_rank if nl_winner_rank else 99
        results['nl_top1'] = 1 if nl_winner_rank == 1 else 0
        results['nl_top3'] = 1 if nl_winner_rank and nl_winner_rank <= 3 else 0
        results['nl_top5'] = 1 if nl_winner_rank and nl_winner_rank <= 5 else 0
        results['nl_top10'] = 1 if nl_winner_rank and nl_winner_rank <= 10 else 0
    else:
        results['nl_winner'] = None
        results['nl_winner_pred_rank'] = 0
        results['nl_top1'] = 0
        results['nl_top3'] = 0
        results['nl_top5'] = 0
        results['nl_top10'] = 0
    
    return results


def validate_models(start_year=2015, end_year=2024, model_names=['lr', 'rf', 'xgb']):
    """
    Validate all models on historical data.
    
    Parameters:
    -----------
    start_year : int
        Start year for validation
    end_year : int
        End year for validation
    model_names : list
        List of model names to test
    
    Returns:
    --------
    dict
        Validation results for all models
    """
    logger.info("="*80)
    logger.info(f"VALIDATING PRE-SEASON MODELS: {start_year}-{end_year}")
    logger.info("="*80)
    
    # Load models and data
    models = load_preseason_models()
    df = load_preseason_data()
    
    # Filter to validation period
    df_val = df[(df['Year'] >= start_year) & (df['Year'] <= end_year)].copy()
    
    all_results = {}
    
    for model_name in model_names:
        logger.info(f"\n{'='*80}")
        logger.info(f"Testing {model_name.upper()} model")
        logger.info(f"{'='*80}")
        
        year_results = []
        
        for year in range(start_year, end_year + 1):
            result = validate_year(year, df_val, models, model_name)
            
            if result:
                year_results.append(result)
                
                # Log year result
                logger.info(f"\n{year}:")
                logger.info(f"  AL MVP: {result.get('al_winner', 'N/A')} - Predicted Rank: {result.get('al_winner_pred_rank', 'N/A')}")
                logger.info(f"  NL MVP: {result.get('nl_winner', 'N/A')} - Predicted Rank: {result.get('nl_winner_pred_rank', 'N/A')}")
        
        # Calculate overall accuracy
        results_df = pd.DataFrame(year_results)
        
        if len(results_df) > 0:
            # Calculate accuracies
            total_winners = results_df['actual_winners'].sum()
            
            top1_correct = results_df['al_top1'].sum() + results_df['nl_top1'].sum()
            top3_correct = results_df['al_top3'].sum() + results_df['nl_top3'].sum()
            top5_correct = results_df['al_top5'].sum() + results_df['nl_top5'].sum()
            top10_correct = results_df['al_top10'].sum() + results_df['nl_top10'].sum()
            
            top1_accuracy = top1_correct / total_winners if total_winners > 0 else 0
            top3_accuracy = top3_correct / total_winners if total_winners > 0 else 0
            top5_accuracy = top5_correct / total_winners if total_winners > 0 else 0
            top10_accuracy = top10_correct / total_winners if total_winners > 0 else 0
            
            summary = {
                'model': model_name.upper(),
                'years_tested': f"{start_year}-{end_year}",
                'total_mvps': total_winners,
                'top1_accuracy': top1_accuracy,
                'top3_accuracy': top3_accuracy,
                'top5_accuracy': top5_accuracy,
                'top10_accuracy': top10_accuracy,
                'top1_correct': top1_correct,
                'top3_correct': top3_correct,
                'top5_correct': top5_correct,
                'top10_correct': top10_correct
            }
            
            all_results[model_name] = {
                'year_results': results_df,
                'summary': summary
            }
            
            logger.info(f"\n{model_name.upper()} Summary:")
            logger.info(f"  Total MVPs: {total_winners}")
            logger.info(f"  Top-1 Accuracy: {top1_accuracy:.2%} ({top1_correct}/{total_winners})")
            logger.info(f"  Top-3 Accuracy: {top3_accuracy:.2%} ({top3_correct}/{total_winners})")
            logger.info(f"  Top-5 Accuracy: {top5_accuracy:.2%} ({top5_correct}/{total_winners})")
            logger.info(f"  Top-10 Accuracy: {top10_accuracy:.2%} ({top10_correct}/{total_winners})")
    
    # Overall comparison
    logger.info("\n" + "="*80)
    logger.info("OVERALL COMPARISON")
    logger.info("="*80)
    
    comparison = []
    for model_name, results in all_results.items():
        comparison.append(results['summary'])
    
    comparison_df = pd.DataFrame(comparison)
    logger.info("\n" + comparison_df.to_string(index=False))
    
    # Compare to baseline (17%)
    logger.info("\n" + "="*80)
    logger.info("COMPARISON TO BASELINE")
    logger.info("="*80)
    logger.info(f"  Baseline (simple 3-year avg): 16.7% top-1 accuracy")
    
    best_model = comparison_df.loc[comparison_df['top1_accuracy'].idxmax()]
    logger.info(f"  Best Model ({best_model['model']}): {best_model['top1_accuracy']:.1%} top-1 accuracy")
    
    improvement = best_model['top1_accuracy'] - 0.167
    logger.info(f"  Improvement: {improvement:+.1%}")
    
    if best_model['top1_accuracy'] > 0.25:
        logger.info(f"\n✅ SUCCESS! Exceeded 25% target accuracy")
    elif best_model['top1_accuracy'] > 0.167:
        logger.info(f"\n✅ IMPROVEMENT! Beat baseline of 16.7%")
    else:
        logger.info(f"\n⚠️  Did not exceed baseline - further tuning needed")
    
    # Save results
    Path('data/results').mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv('data/results/preseason_validation_summary.csv', index=False)
    
    for model_name, results in all_results.items():
        results['year_results'].to_csv(f'data/results/preseason_validation_{model_name}.csv', index=False)
    
    logger.info(f"\n💾 Saved validation results to data/results/")
    
    return all_results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Parse command line arguments
    start_year = 2015
    end_year = 2024
    
    if len(sys.argv) > 1:
        start_year = int(sys.argv[1])
    if len(sys.argv) > 2:
        end_year = int(sys.argv[2])
    
    # Validate all models
    results = validate_models(start_year, end_year, model_names=['lr', 'rf', 'xgb'])
    
    print("\n✅ Validation complete!")

