"""
Validate Ensemble Model with Correct Winner Tracking
Uses the same logic as ensemble_prediction.py but outputs detailed winner information.
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def validate_and_track_winners(start_year=2015, end_year=2024, weight_baseline=0.7):
    """
    Validate ensemble and create detailed CSV of predictions vs actuals.
    
    Uses the SAME logic as the original 70% ensemble validation.
    """
    from ensemble_prediction import load_preseason_models, ensemble_prediction
    
    print("="*80)
    print(f"ENSEMBLE MODEL VALIDATION WITH WINNER TRACKING: {start_year}-{end_year}")
    print(f"Weight: {weight_baseline:.0%} baseline + {1-weight_baseline:.0%} model")
    print("="*80)
    
    # Load data and models
    df = pd.read_csv('data/processed/mvp_preseason_dataset.csv')
    df_val = df[(df['Year'] >= start_year) & (df['Year'] <= end_year)].copy()
    models = load_preseason_models()
    
    all_results = []
    
    for year in range(start_year, end_year + 1):
        df_year = df_val[df_val['Year'] == year].copy()
        
        if len(df_year) == 0:
            print(f"\n{year}: No data")
            continue
        
        print(f"\n{year}:")
        
        # Get ensemble predictions (SAME METHOD AS ORIGINAL)
        predictions = ensemble_prediction(df_year, models, weight_baseline)
        
        # Sort by ensemble probability
        predictions = predictions.sort_values('ensemble_proba', ascending=False)
        
        # Process each league
        for league in ['AL', 'NL']:
            league_preds = predictions[predictions['League'] == league].reset_index(drop=True)
            
            if len(league_preds) == 0:
                continue
            
            # Get predicted winner (#1 ranked)
            predicted_winner = league_preds.iloc[0]['Name']
            predicted_prob = league_preds.iloc[0]['ensemble_proba']
            predicted_war = league_preds.iloc[0].get('WAR', np.nan)
            
            # Get actual MVP winner
            actual_mvp = league_preds[league_preds.get('actual_mvp', 0) == 1]
            
            result = {
                'Year': year,
                'League': league,
                'Predicted_Winner': predicted_winner,
                'Predicted_Prob': predicted_prob,
                'Predicted_WAR': predicted_war,
            }
            
            if len(actual_mvp) > 0:
                actual_winner_name = actual_mvp.iloc[0]['Name']
                result['Actual_Winner'] = actual_winner_name
                
                # Find rank of actual winner
                for idx, row in league_preds.iterrows():
                    if row['Name'] == actual_winner_name:
                        result['Actual_Winner_Rank'] = idx + 1
                        result['Actual_Winner_Prob'] = row['ensemble_proba']
                        break
                else:
                    result['Actual_Winner_Rank'] = 999
                    result['Actual_Winner_Prob'] = 0.0
                
                # Check correctness
                result['Correct_Winner'] = 1 if predicted_winner == actual_winner_name else 0
                result['In_Top3'] = 1 if result['Actual_Winner_Rank'] <= 3 else 0
                result['In_Top5'] = 1 if result['Actual_Winner_Rank'] <= 5 else 0
                result['In_Top10'] = 1 if result['Actual_Winner_Rank'] <= 10 else 0
                
                # Status for display
                if result['Correct_Winner']:
                    status = "✅"
                else:
                    status = f"❌ #{result['Actual_Winner_Rank']}"
                
                print(f"  {league}: Predicted {predicted_winner}, Actual {actual_winner_name} {status}")
            else:
                result['Actual_Winner'] = None
                result['Actual_Winner_Rank'] = None
                result['Actual_Winner_Prob'] = None
                result['Correct_Winner'] = 0
                result['In_Top3'] = 0
                result['In_Top5'] = 0
                result['In_Top10'] = 0
                print(f"  {league}: Predicted {predicted_winner}, Actual [No data]")
            
            all_results.append(result)
    
    # Create DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Calculate summary
    total = len(results_df)
    correct = results_df['Correct_Winner'].sum()
    top3 = results_df['In_Top3'].sum()
    top5 = results_df['In_Top5'].sum()
    top10 = results_df['In_Top10'].sum()
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Total predictions: {total}")
    print(f"Correct winner: {correct}/{total} = {correct/total:.1%}")
    print(f"Winner in top-3: {top3}/{total} = {top3/total:.1%}")
    print(f"Winner in top-5: {top5}/{total} = {top5/total:.1%}")
    print(f"Winner in top-10: {top10}/{total} = {top10/total:.1%}")
    
    # By league
    print("\n" + "-"*80)
    for league in ['AL', 'NL']:
        league_df = results_df[results_df['League'] == league]
        league_correct = league_df['Correct_Winner'].sum()
        league_total = len(league_df)
        print(f"{league}: {league_correct}/{league_total} = {league_correct/league_total:.1%}")
    
    # Save
    output_file = 'data/results/ensemble_winners_2015_2024.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_file, index=False)
    
    print("\n" + "="*80)
    print(f"✅ Saved to: {output_file}")
    print("="*80)
    
    return results_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Run with the same 50-50 weight that showed 70% accuracy
    results = validate_and_track_winners(2015, 2024, weight_baseline=0.5)
    
    print("\n✅ COMPLETE! Check the CSV for full details.")

