"""
Two-Stage Pre-Season MVP Prediction

Stage 1: Predict actual season statistics from historical data (regression)
Stage 2: Predict top-3 finish from predicted statistics (classification)

This separates the "projection problem" from the "award prediction problem".
"""
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_historical_data():
    """Load historical MVP dataset."""
    df = pd.read_csv('data/processed/mvp_dataset.csv')
    logger.info(f"Loaded {len(df)} player-seasons from {df['Year'].min()}-{df['Year'].max()}")
    return df


def create_stage1_training_data(df, target_year, years_back=3):
    """
    Create training data for Stage 1 (stat projection).
    
    For each player in target_year:
    - Features: Averages from previous years_back years
    - Targets: Actual stats from target_year
    
    Parameters:
    -----------
    df : pd.DataFrame
        Full historical dataset
    target_year : int
        Year to predict
    years_back : int
        Years of history to use
    
    Returns:
    --------
    tuple
        (X_features, y_targets, player_info)
    """
    # Get target year data
    target_df = df[df['Year'] == target_year].copy()
    
    if len(target_df) == 0:
        return None, None, None
    
    # Stats to predict (key MVP-relevant stats)
    target_stats = ['WAR', 'HR', 'RBI', 'AVG', 'OBP', 'SLG', 'OPS', 'R', 'H', 'SB']
    
    # Features: historical averages
    feature_rows = []
    target_rows = []
    player_info_rows = []
    
    for idx, player_row in target_df.iterrows():
        player_name = player_row['Name']
        
        # Get player's history
        history = df[
            (df['Name'] == player_name) & 
            (df['Year'] >= target_year - years_back) & 
            (df['Year'] < target_year)
        ].copy()
        
        if len(history) == 0:
            continue  # No history for this player
        
        # Calculate historical averages (exponentially weighted)
        n = len(history)
        weights = np.array([2**i for i in range(n)])
        weights = weights / weights.sum()
        
        feature_dict = {}
        for stat in target_stats:
            if stat in history.columns:
                values = history[stat].values
                feature_dict[f'{stat}_avg'] = np.average(values, weights=weights)
                feature_dict[f'{stat}_last'] = history[stat].iloc[-1]  # Most recent
                if len(history) >= 2:
                    feature_dict[f'{stat}_trend'] = history[stat].iloc[-1] - history[stat].iloc[-2]
                else:
                    feature_dict[f'{stat}_trend'] = 0
            else:
                feature_dict[f'{stat}_avg'] = 0
                feature_dict[f'{stat}_last'] = 0
                feature_dict[f'{stat}_trend'] = 0
        
        # Add age
        if 'Age' in history.columns:
            feature_dict['Age'] = history['Age'].iloc[-1]
            feature_dict['Age_sq'] = feature_dict['Age'] ** 2
        
        # Add games played (health indicator)
        if 'G' in history.columns:
            feature_dict['G_avg'] = history['G'].mean()
            feature_dict['G_last'] = history['G'].iloc[-1]
        
        feature_rows.append(feature_dict)
        
        # Target: actual stats from target year
        target_dict = {}
        for stat in target_stats:
            if stat in player_row.index:
                target_dict[stat] = player_row[stat]
            else:
                target_dict[stat] = 0
        target_rows.append(target_dict)
        
        # Player info
        player_info_rows.append({
            'Name': player_name,
            'Team': player_row.get('Team', ''),
            'League': player_row.get('League', ''),
            'Year': target_year,
            'top3_finish': player_row.get('top3_finish', 0),
            'mvp_winner': player_row.get('mvp_winner', 0)
        })
    
    X = pd.DataFrame(feature_rows)
    y = pd.DataFrame(target_rows)
    player_info = pd.DataFrame(player_info_rows)
    
    return X, y, player_info


def train_stage1_models(train_years=range(2005, 2015)):
    """
    Train Stage 1: Stat projection models.
    
    For each key stat, train a regression model to predict it from historical data.
    
    Parameters:
    -----------
    train_years : range
        Years to use for training
    
    Returns:
    --------
    dict
        Trained models for each stat
    """
    logger.info("="*80)
    logger.info("STAGE 1: TRAINING STAT PROJECTION MODELS")
    logger.info("="*80)
    
    df = load_historical_data()
    
    # Collect training data from all training years
    all_X = []
    all_y = []
    
    for year in train_years:
        X, y, _ = create_stage1_training_data(df, year, years_back=3)
        if X is not None:
            all_X.append(X)
            all_y.append(y)
            logger.info(f"  {year}: {len(X)} projections")
    
    X_train = pd.concat(all_X, ignore_index=True)
    y_train = pd.concat(all_y, ignore_index=True)
    
    # Fill NaNs
    X_train = X_train.fillna(0).replace([np.inf, -np.inf], 0)
    y_train = y_train.fillna(0).replace([np.inf, -np.inf], 0)
    
    logger.info(f"\nTotal training samples: {len(X_train)}")
    logger.info(f"Features: {len(X_train.columns)}")
    logger.info(f"Target stats: {len(y_train.columns)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train a model for each stat
    stat_models = {}
    target_stats = y_train.columns
    
    for stat in target_stats:
        logger.info(f"\nTraining model for {stat}...")
        
        # Use XGBoost for regression
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            random_state=42,
            verbosity=0
        )
        
        model.fit(X_train_scaled, y_train[stat])
        
        # Quick evaluation on training data
        y_pred = model.predict(X_train_scaled)
        mae = mean_absolute_error(y_train[stat], y_pred)
        r2 = r2_score(y_train[stat], y_pred)
        
        logger.info(f"  {stat}: MAE={mae:.3f}, R²={r2:.3f}")
        
        stat_models[stat] = model
    
    # Save models
    Path('models').mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, 'models/stage1_scaler.pkl')
    for stat, model in stat_models.items():
        joblib.dump(model, f'models/stage1_{stat}.pkl')
    
    logger.info(f"\n✅ Saved Stage 1 models to models/")
    
    return {
        'scaler': scaler,
        'models': stat_models,
        'feature_cols': X_train.columns.tolist()
    }


def train_stage2_model(train_years=range(2005, 2015), stage1_artifacts=None):
    """
    Train Stage 2: Top-3 prediction from predicted stats.
    
    Uses the predicted stats from Stage 1 as features to predict top-3 finish.
    
    Parameters:
    -----------
    train_years : range
        Years to use for training
    stage1_artifacts : dict
        Stage 1 models and scaler
    
    Returns:
    --------
    tuple
        (model, scaler, feature_cols)
    """
    logger.info("\n" + "="*80)
    logger.info("STAGE 2: TRAINING TOP-3 PREDICTION MODEL")
    logger.info("="*80)
    
    df = load_historical_data()
    
    if stage1_artifacts is None:
        # Load stage 1 models
        stage1_artifacts = load_stage1_models()
    
    # Collect training data
    all_predicted_stats = []
    all_labels = []
    
    for year in train_years:
        X, y_actual, player_info = create_stage1_training_data(df, year, years_back=3)
        
        if X is None:
            continue
        
        # Fill NaNs
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Predict stats using Stage 1 models
        X_scaled = stage1_artifacts['scaler'].transform(X)
        
        predicted_stats = {}
        for stat, model in stage1_artifacts['models'].items():
            predicted_stats[stat] = model.predict(X_scaled)
        
        predicted_df = pd.DataFrame(predicted_stats)
        
        # Add team context (use historical team wins as proxy)
        if 'team_wins' in df.columns:
            team_wins = []
            for idx, row in player_info.iterrows():
                team_data = df[(df['Team'] == row['Team']) & (df['Year'] == year - 1)]
                if len(team_data) > 0:
                    team_wins.append(team_data['team_wins'].iloc[0])
                else:
                    team_wins.append(81)  # League average
            predicted_df['team_wins'] = team_wins
        
        # Add age
        if 'Age' in X.columns:
            predicted_df['Age'] = X['Age'].values
        
        all_predicted_stats.append(predicted_df)
        all_labels.append(player_info['top3_finish'].values)
    
    X_train = pd.concat(all_predicted_stats, ignore_index=True)
    y_train = np.concatenate(all_labels)
    
    # Fill NaNs
    X_train = X_train.fillna(0).replace([np.inf, -np.inf], 0)
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Features: {len(X_train.columns)}")
    logger.info(f"Top-3 finishers: {y_train.sum()}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train XGBoost classifier
    # Calculate class weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    
    logger.info(f"Class balance: {n_pos} positive, {n_neg} negative")
    logger.info(f"Scale pos weight: {scale_pos_weight:.2f}")
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Save Stage 2 model
    joblib.dump(model, 'models/stage2_top3.pkl')
    joblib.dump(scaler, 'models/stage2_scaler.pkl')
    
    logger.info(f"✅ Saved Stage 2 model to models/")
    
    return model, scaler, X_train.columns.tolist()


def load_stage1_models():
    """Load Stage 1 models from disk."""
    scaler = joblib.load('models/stage1_scaler.pkl')
    
    target_stats = ['WAR', 'HR', 'RBI', 'AVG', 'OBP', 'SLG', 'OPS', 'R', 'H', 'SB']
    models = {}
    
    for stat in target_stats:
        try:
            models[stat] = joblib.load(f'models/stage1_{stat}.pkl')
        except:
            logger.warning(f"Could not load model for {stat}")
    
    return {'scaler': scaler, 'models': models}


def load_stage2_model():
    """Load Stage 2 model from disk."""
    model = joblib.load('models/stage2_top3.pkl')
    scaler = joblib.load('models/stage2_scaler.pkl')
    return model, scaler


def validate_twostage(start_year=2015, end_year=2024):
    """
    Validate two-stage model on historical data.
    
    Parameters:
    -----------
    start_year : int
        Start year
    end_year : int
        End year
    
    Returns:
    --------
    dict
        Validation results
    """
    logger.info("="*80)
    logger.info(f"TWO-STAGE MODEL VALIDATION: {start_year}-{end_year}")
    logger.info("="*80)
    
    df = load_historical_data()
    stage1_artifacts = load_stage1_models()
    stage2_model, stage2_scaler = load_stage2_model()
    
    year_results = []
    
    for year in range(start_year, end_year + 1):
        X, y_actual, player_info = create_stage1_training_data(df, year, years_back=3)
        
        if X is None:
            logger.warning(f"No data for {year}")
            continue
        
        # Fill NaNs
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Stage 1: Predict stats
        X_scaled = stage1_artifacts['scaler'].transform(X)
        
        predicted_stats = {}
        for stat, model in stage1_artifacts['models'].items():
            predicted_stats[stat] = model.predict(X_scaled)
        
        predicted_df = pd.DataFrame(predicted_stats)
        
        # Add team wins and age
        if 'team_wins' in df.columns:
            team_wins = []
            for idx, row in player_info.iterrows():
                team_data = df[(df['Team'] == row['Team']) & (df['Year'] == year - 1)]
                if len(team_data) > 0:
                    team_wins.append(team_data['team_wins'].iloc[0])
                else:
                    team_wins.append(81)
            predicted_df['team_wins'] = team_wins
        
        if 'Age' in X.columns:
            predicted_df['Age'] = X['Age'].values
        
        predicted_df = predicted_df.fillna(0).replace([np.inf, -np.inf], 0)
        
        # Stage 2: Predict top-3
        predicted_scaled = stage2_scaler.transform(predicted_df)
        top3_proba = stage2_model.predict_proba(predicted_scaled)[:, 1]
        
        # Create results
        results = player_info.copy()
        results['top3_proba'] = top3_proba
        results = results.sort_values('top3_proba', ascending=False)
        
        # Calculate accuracy
        result = {'year': year}
        
        for league in ['AL', 'NL']:
            league_preds = results[results['League'] == league].head(10)
            league_actual = results[(results['League'] == league) & (results['top3_finish'] == 1)]
            
            if len(league_actual) > 0:
                actual_names = set(league_actual['Name'].values)
                
                for k in [1, 3, 5, 10]:
                    top_k_names = set(league_preds.head(k)['Name'].values)
                    hits = len(actual_names & top_k_names)
                    result[f'{league.lower()}_top{k}_hits'] = hits
                    result[f'{league.lower()}_total'] = len(actual_names)
        
        year_results.append(result)
        
        # Log
        if 'al_top1_hits' in result:
            logger.info(f"\n{year}:")
            logger.info(f"  AL: {result.get('al_top1_hits', 0)}/{result.get('al_total', 0)} in top-1")
            logger.info(f"  NL: {result.get('nl_top1_hits', 0)}/{result.get('nl_total', 0)} in top-1")
    
    # Calculate overall
    results_df = pd.DataFrame(year_results)
    total_top3 = results_df[['al_total', 'nl_total']].sum().sum()
    
    summary = {
        'method': 'Two-Stage',
        'years': f'{start_year}-{end_year}',
        'total_top3': int(total_top3)
    }
    
    for k in [1, 3, 5, 10]:
        total_hits = (
            results_df[f'al_top{k}_hits'].sum() + 
            results_df[f'nl_top{k}_hits'].sum()
        )
        accuracy = total_hits / total_top3 if total_top3 > 0 else 0
        summary[f'top{k}_accuracy'] = accuracy
        summary[f'top{k}_hits'] = int(total_hits)
    
    logger.info("\n" + "="*80)
    logger.info("TWO-STAGE SUMMARY")
    logger.info("="*80)
    logger.info(f"Total top-3 finishers: {total_top3}")
    logger.info(f"Top-1 Accuracy: {summary['top1_accuracy']:.2%} ({summary['top1_hits']}/{total_top3})")
    logger.info(f"Top-3 Accuracy: {summary['top3_accuracy']:.2%} ({summary['top3_hits']}/{total_top3})")
    logger.info(f"Top-5 Accuracy: {summary['top5_accuracy']:.2%} ({summary['top5_hits']}/{total_top3})")
    logger.info(f"Top-10 Accuracy: {summary['top10_accuracy']:.2%} ({summary['top10_hits']}/{total_top3})")
    
    return {
        'summary': summary,
        'year_results': results_df
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Train both stages
    logger.info("Training two-stage model...")
    
    stage1_artifacts = train_stage1_models(train_years=range(2005, 2015))
    stage2_model, stage2_scaler, stage2_features = train_stage2_model(
        train_years=range(2005, 2015),
        stage1_artifacts=stage1_artifacts
    )
    
    # Validate
    results = validate_twostage(2015, 2024)
    
    # Save results
    Path('data/results').mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results['summary']]).to_csv('data/results/twostage_summary.csv', index=False)
    
    print("\n✅ Two-stage model training and validation complete!")

