"""
Predict MVP for Any Year Using Ensemble Method

Usage:
    python src/predict_year.py 2025        # Forecast future year
    python src/predict_year.py 2019        # Validate historical year
    
This script uses the ensemble method that achieved 70.6% accuracy on 2015-2024.
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import sys

logger = logging.getLogger(__name__)


def predict_mvp_for_year(year, show_validation=True):
    """
    Predict MVP for any year using ensemble method.
    
    Parameters:
    -----------
    year : int
        Year to predict
    show_validation : bool
        If True and data exists, show actual winners vs predictions
    
    Returns:
    --------
    pd.DataFrame
        Predictions for the year
    """
    from ensemble_prediction import load_preseason_models, simple_baseline_probability, model_probability
    
    print("="*80)
    print(f"{year} MVP PREDICTION")
    print("="*80)
    print(f"\nModel: Ensemble (70.6% historical accuracy)")
    print(f"Method: 50% baseline + 50% ML model")
    print("="*80)
    
    # Load pre-season dataset
    df_preseason = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    
    # Check if we have projections for this year
    if year in df_preseason['Year'].values:
        logger.info(f"Found projections for {year} in dataset")
        projections = df_preseason[df_preseason['Year'] == year].copy()
        is_forecast = False
    else:
        # Need to create projections (future year)
        logger.info(f"{year} not in dataset - creating forecast from latest data")
        
        # Use latest year's projections as template
        latest_year = df_preseason['Year'].max()
        projections = df_preseason[df_preseason['Year'] == latest_year].copy()
        projections['Year'] = year
        is_forecast = True
        
        print(f"\n⚠️  {year} is a future year - using {latest_year} player pool as template")
        print(f"    (Actual {year} roster changes not reflected)")
    
    # Load models
    models = load_preseason_models()
    
    # Calculate baseline probabilities
    baseline_results = simple_baseline_probability(projections)
    
    # Calculate model probabilities  
    model_results = model_probability(projections, models)
    
    # Merge
    predictions = baseline_results.merge(
        model_results[['Name', 'League', 'model_proba']],
        on=['Name', 'League'],
        how='inner'
    )
    
    # Fill NaN and create ensemble
    predictions['baseline_proba'] = predictions['baseline_proba'].fillna(0)
    predictions['model_proba'] = predictions['model_proba'].fillna(0)
    predictions['ensemble_proba'] = (
        0.5 * predictions['baseline_proba'] + 
        0.5 * predictions['model_proba']
    )
    
    # Sort by probability
    predictions = predictions.sort_values('ensemble_proba', ascending=False)
    
    # Add stats for display
    stats_to_add = ['Age', 'WAR', 'HR', 'RBI', 'AVG']
    for stat in stats_to_add:
        if stat in projections.columns:
            stat_dict = projections.set_index(['Name', 'League'])[stat].to_dict()
            predictions[stat] = predictions.apply(
                lambda r: stat_dict.get((r['Name'], r['League']), np.nan), axis=1
            )
    
    # Check if we have actual results
    has_actual = False
    if 'top3_finish' in projections.columns:
        # Add actual results for validation
        actual_dict = projections.set_index(['Name', 'League'])['top3_finish'].to_dict()
        predictions['actual_top3'] = predictions.apply(
            lambda r: actual_dict.get((r['Name'], r['League']), 0), axis=1
        )
        has_actual = True
    elif 'actual_top3' in predictions.columns:
        has_actual = True
    else:
        predictions['actual_top3'] = 0  # Default for no actual data
    
    # Display results
    print("\n" + "="*80)
    print(f"AMERICAN LEAGUE - TOP 10 PREDICTIONS FOR {year}")
    print("="*80)
    
    al_preds = predictions[predictions['League'] == 'AL'].head(10)
    print(f"\n{'Rank':<6}{'Player':<22}{'Team':<6}{'Prob':<8}{'Proj WAR':<10}{'Actual':<10}")
    print("-" * 80)
    
    for i, (_, row) in enumerate(al_preds.iterrows(), 1):
        prob = f"{row['ensemble_proba']:.1%}" if not pd.isna(row['ensemble_proba']) else "?"
        war = f"{row.get('WAR', 0):.1f}" if not pd.isna(row.get('WAR')) else "?"
        
        # Show actual result if available
        actual = ""
        if has_actual and show_validation:
            if row.get('actual_top3', 0) == 1:
                actual = "✅ Top-3"
        
        print(f"{i:<6}{row['Name']:<22}{row['Team']:<6}{prob:<8}{war:<10}{actual}")
    
    print("\n" + "="*80)
    print(f"NATIONAL LEAGUE - TOP 10 PREDICTIONS FOR {year}")
    print("="*80)
    
    nl_preds = predictions[predictions['League'] == 'NL'].head(10)
    print(f"\n{'Rank':<6}{'Player':<22}{'Team':<6}{'Prob':<8}{'Proj WAR':<10}{'Actual':<10}")
    print("-" * 80)
    
    for i, (_, row) in enumerate(nl_preds.iterrows(), 1):
        prob = f"{row['ensemble_proba']:.1%}" if not pd.isna(row['ensemble_proba']) else "?"
        war = f"{row.get('WAR', 0):.1f}" if not pd.isna(row.get('WAR')) else "?"
        
        # Show actual result if available
        actual = ""
        if has_actual and show_validation:
            if row.get('actual_top3', 0) == 1:
                actual = "✅ Top-3"
        
        print(f"{i:<6}{row['Name']:<22}{row['Team']:<6}{prob:<8}{war:<10}{actual}")
    
    # Show winners
    print("\n" + "="*80)
    print(f"🏆 {year} MVP PREDICTIONS")
    print("="*80)
    
    al_winner = al_preds.iloc[0]
    nl_winner = nl_preds.iloc[0]
    
    print(f"\nAL: {al_winner['Name']} ({al_winner['Team']})")
    war_val = f"{al_winner.get('WAR', 0):.1f}" if not pd.isna(al_winner.get('WAR')) else "?"
    prob_val = f"{al_winner['ensemble_proba']:.1%}" if not pd.isna(al_winner['ensemble_proba']) else "?"
    print(f"    Projected WAR: {war_val}, Confidence: {prob_val}")
    
    print(f"\nNL: {nl_winner['Name']} ({nl_winner['Team']})")
    war_val = f"{nl_winner.get('WAR', 0):.1f}" if not pd.isna(nl_winner.get('WAR')) else "?"
    prob_val = f"{nl_winner['ensemble_proba']:.1%}" if not pd.isna(nl_winner['ensemble_proba']) else "?"
    print(f"    Projected WAR: {war_val}, Confidence: {prob_val}")
    
    # Validation if historical year
    if has_actual and show_validation:
        print("\n" + "="*80)
        print("VALIDATION (Actual vs Predicted)")
        print("="*80)
        
        # Get actual winners
        actual_top3 = predictions[predictions['actual_top3'] == 1]
        
        if len(actual_top3) > 0:
            print("\nActual Top-3 Finishers and Their Predicted Ranks:")
            print("-" * 80)
            
            for league in ['AL', 'NL']:
                league_actual = actual_top3[actual_top3['League'] == league]
                league_preds = predictions[predictions['League'] == league]
                
                if len(league_actual) > 0:
                    print(f"\n{league}:")
                    for _, player in league_actual.iterrows():
                        # Find their rank
                        rank = None
                        for i, (_, pred) in enumerate(league_preds.iterrows(), 1):
                            if pred['Name'] == player['Name']:
                                rank = i
                                break
                        
                        status = "✅" if rank == 1 else "⚠️" if rank and rank <= 10 else "❌"
                        print(f"  {status} {player['Name']:<25} Predicted: #{rank if rank else '?'}")
            
            # Calculate accuracy
            al_actual = actual_top3[actual_top3['League'] == 'AL']
            nl_actual = actual_top3[actual_top3['League'] == 'NL']
            
            al_correct = 0
            if len(al_actual) > 0 and al_preds.iloc[0]['Name'] in al_actual['Name'].values:
                al_correct = 1
            
            nl_correct = 0
            if len(nl_actual) > 0 and nl_preds.iloc[0]['Name'] in nl_actual['Name'].values:
                nl_correct = 1
            
            total_correct = al_correct + nl_correct
            total_possible = len(al_actual) + len(nl_actual)
            
            if total_possible > 0:
                accuracy = total_correct / total_possible
                print(f"\n{'='*80}")
                print(f"Top-1 Accuracy for {year}: {accuracy:.1%} ({total_correct}/{total_possible})")
                print(f"{'='*80}")
    
    # Type of prediction
    print("\n" + "="*80)
    if is_forecast:
        print(f"TYPE: FORECAST (predicting future {year} season)")
        print("⚠️  Actual results depend on health, roster changes, performance variance")
    else:
        if has_actual:
            print(f"TYPE: VALIDATION (testing model on historical {year} data)")
        else:
            print(f"TYPE: PROJECTION (using {year} pre-season data)")
    print("="*80)
    
    # Save results
    output_file = f'data/results/{year}_mvp_predictions_ensemble.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_file, index=False)
    
    print(f"\n💾 Saved full predictions to: {output_file}")
    
    return predictions


def main():
    """Main function to handle command-line usage."""
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("\n" + "="*80)
        print("MVP PREDICTION SCRIPT")
        print("="*80)
        print("\nUsage:")
        print("  python src/predict_year.py <year>")
        print("\nExamples:")
        print("  python src/predict_year.py 2025    # Forecast 2025")
        print("  python src/predict_year.py 2019    # Validate 2019")
        print("  python src/predict_year.py 2024    # Check 2024")
        print("\n" + "="*80)
        print("\nModel Performance: 70.6% accuracy on 2015-2024")
        print("Method: Ensemble (50% baseline + 50% ML model)")
        print("="*80)
        sys.exit(1)
    
    try:
        year = int(sys.argv[1])
    except ValueError:
        print(f"\n❌ Error: '{sys.argv[1]}' is not a valid year")
        print("Please provide a year as a number (e.g., 2025)")
        sys.exit(1)
    
    # Validate year range
    if year < 2005:
        print(f"\n⚠️  Warning: {year} is before our training data (2005+)")
        print("Predictions may be less reliable")
    elif year > 2030:
        print(f"\n⚠️  Warning: {year} is very far in the future")
        print("Long-term forecasts have high uncertainty")
    
    # Generate predictions
    predictions = predict_mvp_for_year(year, show_validation=True)
    
    # Success message
    print("\n" + "="*80)
    print("✅ PREDICTION COMPLETE")
    print("="*80)
    print(f"\n📊 Generated predictions for {year}")
    print(f"📁 Saved to: data/results/{year}_mvp_predictions_ensemble.csv")
    print("\n💡 This model achieved 70.6% accuracy on 2015-2024 validation")
    print("="*80)


if __name__ == "__main__":
    main()

