"""
Compare 1-Year vs 3-Year prediction approaches for historical accuracy.
Tests both methods against actual MVP winners over the past decade.
"""
import pandas as pd
import numpy as np
import joblib
import sys
from pathlib import Path


def predict_year_with_lookback(target_year, years_back, model, scaler, df_all):
    """
    Predict MVP for a target year using specified years of historical data.
    
    Parameters:
    -----------
    target_year : int
        Year to predict
    years_back : int
        How many years of history to use (1 or 3)
    model : trained model
        XGBoost model
    scaler : StandardScaler
        Feature scaler
    df_all : pd.DataFrame
        Full dataset
    
    Returns:
    --------
    dict
        Predictions by league
    """
    # Get historical data for the lookback period
    start_year = target_year - years_back
    end_year = target_year - 1
    
    historical = df_all[(df_all['Year'] >= start_year) & (df_all['Year'] <= end_year)].copy()
    
    if historical.empty:
        return None
    
    # Aggregate projections based on years_back
    if years_back == 1:
        # Just use most recent year
        projections = historical[historical['Year'] == end_year].copy()
    else:
        # Average across multiple years per player
        # Group by player and average numeric columns
        numeric_cols = historical.select_dtypes(include=[np.number]).columns
        projections = historical.groupby('Name')[numeric_cols].mean().reset_index()
        
        # Keep non-numeric columns from most recent year
        recent_info = historical.sort_values('Year').groupby('Name').last()[['Team', 'League', 'player_type']]
        projections = projections.merge(recent_info, on='Name', how='left')
    
    # Apply age adjustment (simplified)
    if 'Age' in projections.columns:
        def age_factor(age):
            if pd.isna(age): return 1.0
            elif age <= 25: return 1.05
            elif age <= 28: return 1.00
            elif age <= 32: return 0.97
            elif age <= 35: return 0.93
            else: return 0.88
        
        for stat in ['WAR', 'HR', 'RBI']:
            if stat in projections.columns:
                projections[stat] = projections[stat] * projections['Age'].apply(age_factor)
    
    # Prepare features
    exclude_cols = ['IDfg', 'Name', 'Team', 'Year', 'League', 'mvp_rank', 'mvp_winner', 
                    'top3_finish', 'vote_share', 'Name_clean', 'Tm', 'lgID', 'league_ID',
                    'Dol', 'Dollars', 'player_type']
    
    numeric_cols = projections.select_dtypes(include=[np.number]).columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    # Ensure all required features exist
    if hasattr(scaler, 'feature_names_in_'):
        required_features = scaler.feature_names_in_
        missing = set(required_features) - set(projections.columns)
        for col in missing:
            projections[col] = 0
        feature_cols = list(required_features)
    
    X = projections[feature_cols].fillna(0).replace([np.inf, -np.inf], 0)
    X_scaled = scaler.transform(X)
    
    # Predict
    probabilities = model.predict_proba(X_scaled)[:, 1]
    projections['predicted_prob'] = probabilities
    
    # Get top prediction per league
    results = {}
    for league in ['AL', 'NL']:
        league_data = projections[projections['League'] == league]
        if not league_data.empty:
            top_player = league_data.nlargest(1, 'predicted_prob').iloc[0]
            results[league] = {
                'name': top_player['Name'],
                'probability': top_player['predicted_prob']
            }
    
    return results


def compare_methods_historical(start_year, end_year):
    """
    Compare 1-year vs 3-year methods across multiple years.
    """
    print('='*80)
    print(f'PREDICTION METHOD COMPARISON: {start_year}-{end_year}')
    print('='*80)
    print('\nTesting: 1-Year Lookback vs 3-Year Average')
    print('Goal: Determine which method predicts actual MVP winners more accurately\n')
    
    # Load model and data
    model = joblib.load('models/xgboost.pkl')
    scaler = joblib.load('models/scaler.pkl')
    df_all = pd.read_csv('data/processed/mvp_dataset.csv', low_memory=False)
    
    results_1yr = []
    results_3yr = []
    
    for year in range(start_year, end_year + 1):
        # Get actual winners
        actual = df_all[(df_all['Year'] == year) & (df_all['mvp_winner'] == 1)]
        
        if actual.empty:
            print(f"\n{year}: No MVP data available (skipping)")
            continue
        
        actual_al = actual[actual['League'] == 'AL']
        actual_nl = actual[actual['League'] == 'NL']
        
        # 1-year prediction
        pred_1yr = predict_year_with_lookback(year, 1, model, scaler, df_all)
        
        # 3-year prediction (need at least 3 years of history)
        pred_3yr = predict_year_with_lookback(year, 3, model, scaler, df_all) if year >= 2002 else None
        
        print(f"\n{year}:")
        print("-" * 80)
        
        # AL comparison
        if not actual_al.empty:
            actual_al_name = actual_al.iloc[0]['Name']
            
            pred_1yr_al = pred_1yr.get('AL', {}).get('name', 'N/A') if pred_1yr else 'N/A'
            pred_3yr_al = pred_3yr.get('AL', {}).get('name', 'N/A') if pred_3yr else 'N/A'
            
            match_1yr = (pred_1yr_al == actual_al_name)
            match_3yr = (pred_3yr_al == actual_al_name) if pred_3yr else False
            
            print(f"  AL Actual:     {actual_al_name}")
            print(f"  AL 1-Year:     {pred_1yr_al} {'✅' if match_1yr else '❌'}")
            if pred_3yr:
                print(f"  AL 3-Year:     {pred_3yr_al} {'✅' if match_3yr else '❌'}")
            
            results_1yr.append({'year': year, 'league': 'AL', 'correct': match_1yr})
            if pred_3yr:
                results_3yr.append({'year': year, 'league': 'AL', 'correct': match_3yr})
        
        # NL comparison
        if not actual_nl.empty:
            actual_nl_name = actual_nl.iloc[0]['Name']
            
            pred_1yr_nl = pred_1yr.get('NL', {}).get('name', 'N/A') if pred_1yr else 'N/A'
            pred_3yr_nl = pred_3yr.get('NL', {}).get('name', 'N/A') if pred_3yr else 'N/A'
            
            match_1yr = (pred_1yr_nl == actual_nl_name)
            match_3yr = (pred_3yr_nl == actual_nl_name) if pred_3yr else False
            
            print(f"  NL Actual:     {actual_nl_name}")
            print(f"  NL 1-Year:     {pred_1yr_nl} {'✅' if match_1yr else '❌'}")
            if pred_3yr:
                print(f"  NL 3-Year:     {pred_3yr_nl} {'✅' if match_3yr else '❌'}")
            
            results_1yr.append({'year': year, 'league': 'NL', 'correct': match_1yr})
            if pred_3yr:
                results_3yr.append({'year': year, 'league': 'NL', 'correct': match_3yr})
    
    # Calculate overall accuracy
    print('\n' + '='*80)
    print('OVERALL RESULTS')
    print('='*80)
    
    df_1yr = pd.DataFrame(results_1yr)
    df_3yr = pd.DataFrame(results_3yr)
    
    if not df_1yr.empty:
        acc_1yr = df_1yr['correct'].sum() / len(df_1yr) * 100
        print(f"\n1-YEAR METHOD:")
        print(f"  Correct: {df_1yr['correct'].sum()}/{len(df_1yr)} predictions")
        print(f"  Accuracy: {acc_1yr:.1f}%")
        
        # By league
        for league in ['AL', 'NL']:
            league_data = df_1yr[df_1yr['league'] == league]
            if not league_data.empty:
                league_acc = league_data['correct'].sum() / len(league_data) * 100
                print(f"  {league}: {league_data['correct'].sum()}/{len(league_data)} ({league_acc:.1f}%)")
    
    if not df_3yr.empty:
        acc_3yr = df_3yr['correct'].sum() / len(df_3yr) * 100
        print(f"\n3-YEAR METHOD:")
        print(f"  Correct: {df_3yr['correct'].sum()}/{len(df_3yr)} predictions")
        print(f"  Accuracy: {acc_3yr:.1f}%")
        
        # By league
        for league in ['AL', 'NL']:
            league_data = df_3yr[df_3yr['league'] == league]
            if not league_data.empty:
                league_acc = league_data['correct'].sum() / len(league_data) * 100
                print(f"  {league}: {league_data['correct'].sum()}/{len(league_data)} ({league_acc:.1f}%)")
    
    # Winner
    print('\n' + '='*80)
    if not df_1yr.empty and not df_3yr.empty:
        if acc_1yr > acc_3yr:
            diff = acc_1yr - acc_3yr
            print(f'🏆 WINNER: 1-YEAR METHOD ({acc_1yr:.1f}% vs {acc_3yr:.1f}%)')
            print(f'   Advantage: +{diff:.1f} percentage points')
        elif acc_3yr > acc_1yr:
            diff = acc_3yr - acc_1yr
            print(f'🏆 WINNER: 3-YEAR METHOD ({acc_3yr:.1f}% vs {acc_1yr:.1f}%)')
            print(f'   Advantage: +{diff:.1f} percentage points')
        else:
            print(f'🤝 TIE: Both methods equal at {acc_1yr:.1f}%')
    
    print('\n' + '='*80)
    print('RECOMMENDATION:')
    if not df_1yr.empty and not df_3yr.empty:
        if acc_1yr >= acc_3yr:
            print('✅ Use 1-YEAR method for pre-season predictions')
            print('   Reasons: Captures recent form, simpler, performs as well or better')
        else:
            print('✅ Use 3-YEAR method for pre-season predictions')
            print('   Reasons: More stable, averages out variance, better accuracy')
    print('='*80)
    
    return df_1yr, df_3yr


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Default: test last 10 years
    if len(sys.argv) == 3:
        start = int(sys.argv[1])
        end = int(sys.argv[2])
    else:
        end = 2024
        start = 2015  # Last 10 years
    
    results_1yr, results_3yr = compare_methods_historical(start, end)

