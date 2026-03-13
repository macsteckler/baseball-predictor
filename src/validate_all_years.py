"""
Validate Ensemble Model on All Historical Years (2015-2024)
Generates comprehensive comparison of predictions vs actual results.
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def predict_and_validate_year(year):
    """
    Generate predictions for a year and compare to actual results.
    
    Parameters:
    -----------
    year : int
        Year to predict and validate
    
    Returns:
    --------
    dict
        Results including predictions and actuals
    """
    from ensemble_prediction import load_preseason_models, simple_baseline_probability, model_probability
    
    logger.info(f"Processing {year}...")
    
    # Load pre-season dataset
    df_preseason = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    
    # Check if we have projections for this year
    if year not in df_preseason['Year'].values:
        logger.warning(f"No data for {year}")
        return None
    
    projections = df_preseason[df_preseason['Year'] == year].copy()
    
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
    
    # Get actual top-3 finishers
    if 'top3_finish' in projections.columns:
        actual_dict = projections.set_index(['Name', 'League'])['top3_finish'].to_dict()
        predictions['actual_top3'] = predictions.apply(
            lambda r: actual_dict.get((r['Name'], r['League']), 0), axis=1
        )
    else:
        predictions['actual_top3'] = 0
    
    # Get MVP winners
    if 'mvp_winner' in projections.columns:
        winner_dict = projections.set_index(['Name', 'League'])['mvp_winner'].to_dict()
        predictions['actual_winner'] = predictions.apply(
            lambda r: winner_dict.get((r['Name'], r['League']), 0), axis=1
        )
    else:
        predictions['actual_winner'] = 0
    
    # Get stats for display
    for stat in ['WAR', 'HR', 'RBI', 'AVG', 'Age']:
        if stat in projections.columns:
            stat_dict = projections.set_index(['Name', 'League'])[stat].to_dict()
            predictions[stat] = predictions.apply(
                lambda r: stat_dict.get((r['Name'], r['League']), np.nan), axis=1
            )
    
    # Process AL
    al_preds = predictions[predictions['League'] == 'AL'].reset_index(drop=True)
    al_actual = al_preds[al_preds['actual_winner'] == 1]
    
    al_result = {
        'Year': year,
        'League': 'AL',
        'Predicted_Winner': al_preds.iloc[0]['Name'] if len(al_preds) > 0 else None,
        'Predicted_Rank': 1,
        'Predicted_Prob': al_preds.iloc[0]['ensemble_proba'] if len(al_preds) > 0 else None,
        'Predicted_WAR': al_preds.iloc[0].get('WAR', np.nan) if len(al_preds) > 0 else None,
    }
    
    if len(al_actual) > 0:
        actual_winner = al_actual.iloc[0]
        al_result['Actual_Winner'] = actual_winner['Name']
        
        # Find rank of actual winner in predictions
        for i, (_, row) in enumerate(al_preds.iterrows(), 1):
            if row['Name'] == actual_winner['Name']:
                al_result['Actual_Winner_Predicted_Rank'] = i
                al_result['Actual_Winner_Prob'] = row['ensemble_proba']
                break
        else:
            al_result['Actual_Winner_Predicted_Rank'] = 999
            al_result['Actual_Winner_Prob'] = 0
        
        # Check if correct
        al_result['Correct_Top1'] = 1 if al_result['Predicted_Winner'] == al_result['Actual_Winner'] else 0
        al_result['Correct_Top3'] = 1 if al_result['Actual_Winner_Predicted_Rank'] <= 3 else 0
        al_result['Correct_Top5'] = 1 if al_result['Actual_Winner_Predicted_Rank'] <= 5 else 0
        al_result['Correct_Top10'] = 1 if al_result['Actual_Winner_Predicted_Rank'] <= 10 else 0
    else:
        al_result['Actual_Winner'] = None
        al_result['Actual_Winner_Predicted_Rank'] = None
        al_result['Actual_Winner_Prob'] = None
        al_result['Correct_Top1'] = 0
        al_result['Correct_Top3'] = 0
        al_result['Correct_Top5'] = 0
        al_result['Correct_Top10'] = 0
    
    # Process NL
    nl_preds = predictions[predictions['League'] == 'NL'].reset_index(drop=True)
    nl_actual = nl_preds[nl_preds['actual_winner'] == 1]
    
    nl_result = {
        'Year': year,
        'League': 'NL',
        'Predicted_Winner': nl_preds.iloc[0]['Name'] if len(nl_preds) > 0 else None,
        'Predicted_Rank': 1,
        'Predicted_Prob': nl_preds.iloc[0]['ensemble_proba'] if len(nl_preds) > 0 else None,
        'Predicted_WAR': nl_preds.iloc[0].get('WAR', np.nan) if len(nl_preds) > 0 else None,
    }
    
    if len(nl_actual) > 0:
        actual_winner = nl_actual.iloc[0]
        nl_result['Actual_Winner'] = actual_winner['Name']
        
        # Find rank of actual winner in predictions
        for i, (_, row) in enumerate(nl_preds.iterrows(), 1):
            if row['Name'] == actual_winner['Name']:
                nl_result['Actual_Winner_Predicted_Rank'] = i
                nl_result['Actual_Winner_Prob'] = row['ensemble_proba']
                break
        else:
            nl_result['Actual_Winner_Predicted_Rank'] = 999
            nl_result['Actual_Winner_Prob'] = 0
        
        # Check if correct
        nl_result['Correct_Top1'] = 1 if nl_result['Predicted_Winner'] == nl_result['Actual_Winner'] else 0
        nl_result['Correct_Top3'] = 1 if nl_result['Actual_Winner_Predicted_Rank'] <= 3 else 0
        nl_result['Correct_Top5'] = 1 if nl_result['Actual_Winner_Predicted_Rank'] <= 5 else 0
        nl_result['Correct_Top10'] = 1 if nl_result['Actual_Winner_Predicted_Rank'] <= 10 else 0
    else:
        nl_result['Actual_Winner'] = None
        nl_result['Actual_Winner_Predicted_Rank'] = None
        nl_result['Actual_Winner_Prob'] = None
        nl_result['Correct_Top1'] = 0
        nl_result['Correct_Top3'] = 0
        nl_result['Correct_Top5'] = 0
        nl_result['Correct_Top10'] = 0
    
    return [al_result, nl_result]


def validate_all_years(start_year=2015, end_year=2024):
    """
    Run validation for all years and compile comprehensive report.
    
    Parameters:
    -----------
    start_year : int
        First year to validate
    end_year : int
        Last year to validate
    
    Returns:
    --------
    pd.DataFrame
        Complete validation results
    """
    print("="*80)
    print(f"ENSEMBLE MODEL VALIDATION: {start_year}-{end_year}")
    print("="*80)
    print("\nRunning predictions for each year...")
    print("="*80)
    
    all_results = []
    
    for year in range(start_year, end_year + 1):
        print(f"\n{year}...", end=" ")
        
        year_results = predict_and_validate_year(year)
        
        if year_results:
            all_results.extend(year_results)
            
            # Quick summary
            al = year_results[0]
            nl = year_results[1]
            
            al_status = "✅" if al['Correct_Top1'] else f"❌ (Actual: {al['Actual_Winner']} #{al['Actual_Winner_Predicted_Rank']})"
            nl_status = "✅" if nl['Correct_Top1'] else f"❌ (Actual: {nl['Actual_Winner']} #{nl['Actual_Winner_Predicted_Rank']})"
            
            print(f"AL: {al['Predicted_Winner']} {al_status}, NL: {nl['Predicted_Winner']} {nl_status}")
        else:
            print("No data")
    
    # Create DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Calculate summary statistics
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    total = len(results_df)
    top1_correct = results_df['Correct_Top1'].sum()
    top3_correct = results_df['Correct_Top3'].sum()
    top5_correct = results_df['Correct_Top5'].sum()
    top10_correct = results_df['Correct_Top10'].sum()
    
    print(f"\nTotal Predictions: {total}")
    print(f"Top-1 Accuracy: {top1_correct}/{total} = {top1_correct/total:.1%}")
    print(f"Top-3 Accuracy: {top3_correct}/{total} = {top3_correct/total:.1%}")
    print(f"Top-5 Accuracy: {top5_correct}/{total} = {top5_correct/total:.1%}")
    print(f"Top-10 Accuracy: {top10_correct}/{total} = {top10_correct/total:.1%}")
    
    # By league
    print("\n" + "-"*80)
    print("BY LEAGUE:")
    print("-"*80)
    
    for league in ['AL', 'NL']:
        league_df = results_df[results_df['League'] == league]
        league_total = len(league_df)
        league_top1 = league_df['Correct_Top1'].sum()
        
        print(f"\n{league}: {league_top1}/{league_total} = {league_top1/league_total:.1%}")
        
        # Show each year
        for _, row in league_df.iterrows():
            if row['Correct_Top1']:
                status = "✅"
            elif pd.isna(row['Actual_Winner_Predicted_Rank']):
                status = "❌ #?"
            else:
                status = f"❌ #{int(row['Actual_Winner_Predicted_Rank'])}"
            print(f"  {int(row['Year'])}: Predicted {row['Predicted_Winner']}, Actual {row['Actual_Winner']} {status}")
    
    # Save to CSV
    output_file = 'data/results/ensemble_validation_2015_2024.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)
    
    print("\n" + "="*80)
    print(f"✅ Saved detailed results to: {output_file}")
    print("="*80)
    
    return results_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Run validation
    results = validate_all_years(2015, 2024)
    
    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)
    print("\nResults saved to: data/results/ensemble_validation_2015_2024.csv")
    print("\nColumns in CSV:")
    print("  - Year, League")
    print("  - Predicted_Winner, Predicted_Rank, Predicted_Prob, Predicted_WAR")
    print("  - Actual_Winner, Actual_Winner_Predicted_Rank, Actual_Winner_Prob")
    print("  - Correct_Top1, Correct_Top3, Correct_Top5, Correct_Top10")
    print("\n" + "="*80)

