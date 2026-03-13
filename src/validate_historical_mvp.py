"""
Historical MVP Prediction Validation
Test the model's predictions against actual MVP winners from any year.
"""
import pandas as pd
import numpy as np
import joblib
import sys


def validate_year(year):
    """
    Validate model predictions for a specific year.
    
    Parameters:
    -----------
    year : int
        Year to validate (must be in dataset)
    
    Returns:
    --------
    dict
        Validation results
    """
    print('='*80)
    print(f'{year} MVP PREDICTION VALIDATION')
    print('='*80)
    
    # Load model
    model = joblib.load('models/xgboost.pkl')
    scaler = joblib.load('models/scaler.pkl')
    
    # Load data for specified year
    df = pd.read_csv('data/processed/mvp_dataset.csv', low_memory=False)
    df_year = df[df['Year'] == year].copy()
    
    if df_year.empty:
        print(f"\n❌ Error: No data found for {year}")
        print(f"Available years: {df['Year'].min()}-{df['Year'].max()}")
        return None
    
    print(f'\nAnalyzing {len(df_year)} qualified players from {year} season')
    
    # Prepare features
    exclude_cols = ['IDfg', 'Name', 'Team', 'Year', 'League', 'mvp_rank', 'mvp_winner', 
                    'top3_finish', 'vote_share', 'Name_clean', 'Tm', 'lgID', 'league_ID',
                    'Dol', 'Dollars']
    numeric_cols = df_year.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    X = df_year[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    X_scaled = scaler.transform(X)
    
    # Predict
    probabilities = model.predict_proba(X_scaled)[:, 1]
    df_year['predicted_mvp_probability'] = probabilities
    
    # Results
    results = df_year[['Name', 'Team', 'League', 'player_type', 'WAR', 
                       'mvp_winner', 'predicted_mvp_probability']].copy()
    results = results.sort_values('predicted_mvp_probability', ascending=False)
    
    # Display top 10
    print('\n' + '='*80)
    print('TOP 10 CANDIDATES (MODEL PREDICTIONS):')
    print('='*80)
    display = results.head(10).copy()
    display['Actual'] = display['mvp_winner'].map({1: '✅ MVP', 0: ''})
    print(display[['Name', 'Team', 'League', 'WAR', 'predicted_mvp_probability', 'Actual']].to_string(index=False))
    
    # By league
    print('\n' + '='*80)
    print('LEAGUE BREAKDOWN:')
    print('='*80)
    
    validation_results = {}
    
    for league in ['AL', 'NL']:
        league_results = results[results['League'] == league].head(5)
        actual_winner = results[(results['League'] == league) & (results['mvp_winner'] == 1)]
        
        print(f'\n{league} Top 5:')
        league_display = league_results.copy()
        league_display['Actual'] = league_display['mvp_winner'].map({1: '✅', 0: ''})
        print(league_display[['Name', 'Team', 'WAR', 'predicted_mvp_probability', 'Actual']].to_string(index=False))
        
        # Check accuracy
        predicted = league_results.iloc[0]
        
        if not actual_winner.empty:
            actual = actual_winner.iloc[0]
            correct = (predicted['Name'] == actual['Name'])
            
            if correct:
                print(f"  ✅ CORRECT: Predicted {predicted['Name']} ({predicted['predicted_mvp_probability']:.1%})")
            else:
                actual_rank = (league_results['predicted_mvp_probability'] > actual['predicted_mvp_probability']).sum() + 1
                print(f"  ❌ Predicted: {predicted['Name']} ({predicted['predicted_mvp_probability']:.1%})")
                print(f"     Actual: {actual['Name']} (ranked #{actual_rank}, {actual['predicted_mvp_probability']:.1%})")
            
            validation_results[league] = {
                'predicted': predicted['Name'],
                'actual': actual['Name'],
                'correct': correct,
                'predicted_prob': predicted['predicted_mvp_probability'],
                'actual_prob': actual['predicted_mvp_probability']
            }
    
    # Summary
    print('\n' + '='*80)
    print('SUMMARY:')
    print('='*80)
    
    correct_count = sum(1 for v in validation_results.values() if v['correct'])
    total_count = len(validation_results)
    
    print(f"\nAccuracy: {correct_count}/{total_count} leagues correct ({correct_count/total_count*100:.0f}%)")
    
    if correct_count == 2:
        print("🎉 Perfect prediction! Both leagues correct!")
    elif correct_count == 1:
        print("👍 Good prediction! One league correct.")
    else:
        print("📊 The model had different rankings than voters.")
    
    print('\n' + '='*80)
    
    return validation_results


def validate_multiple_years(start_year, end_year):
    """
    Validate predictions across multiple years.
    """
    print('='*80)
    print(f'MULTI-YEAR VALIDATION: {start_year}-{end_year}')
    print('='*80)
    
    all_results = []
    
    for year in range(start_year, end_year + 1):
        print(f'\n\nValidating {year}...')
        result = validate_year(year)
        if result:
            all_results.append((year, result))
    
    # Overall summary
    print('\n\n' + '='*80)
    print('OVERALL VALIDATION SUMMARY')
    print('='*80)
    
    total_leagues = 0
    correct_leagues = 0
    
    for year, results in all_results:
        al_status = "✅" if results.get('AL', {}).get('correct', False) else "❌"
        nl_status = "✅" if results.get('NL', {}).get('correct', False) else "❌"
        
        print(f"{year}: AL {al_status} {results.get('AL', {}).get('predicted', 'N/A')} | "
              f"NL {nl_status} {results.get('NL', {}).get('predicted', 'N/A')}")
        
        for league_result in results.values():
            total_leagues += 1
            if league_result.get('correct', False):
                correct_leagues += 1
    
    if total_leagues > 0:
        accuracy = correct_leagues / total_leagues * 100
        print(f'\nOverall Accuracy: {correct_leagues}/{total_leagues} ({accuracy:.1f}%)')
    
    print('='*80)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    if len(sys.argv) == 1:
        # Default: validate 2019
        validate_year(2019)
    elif len(sys.argv) == 2:
        # Single year
        year = int(sys.argv[1])
        validate_year(year)
    elif len(sys.argv) == 3:
        # Year range
        start = int(sys.argv[1])
        end = int(sys.argv[2])
        validate_multiple_years(start, end)

