"""
Pre-Season MVP Prediction Modeling Module
Trains models specifically for pre-season MVP predictions using projection-like features.

Trains 6 models total:
- 3 models for predicting top-3 finish (Logistic Regression, Random Forest, XGBoost)
- 3 models for predicting MVP winner (Logistic Regression, Random Forest, XGBoost)
"""
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report
)
import xgboost as xgb
import joblib
from pathlib import Path

logger = logging.getLogger(__name__)


def load_preseason_data(filepath='data/processed/mvp_preseason_dataset.csv'):
    """
    Load pre-season training dataset.
    
    Returns:
    --------
    pd.DataFrame
        Pre-season dataset with projection features
    """
    logger.info(f"Loading pre-season data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} projections from {df['Year'].min()}-{df['Year'].max()}")
    return df


def prepare_features_and_targets(df):
    """
    Prepare feature matrix X and target vectors for both tasks.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Pre-season dataset
    
    Returns:
    --------
    tuple
        (X, y_winner, y_top3, feature_cols)
    """
    logger.info("Preparing features and target variables")
    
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
    
    X = df_clean
    y_winner = df['mvp_winner'].fillna(0).astype(int)
    y_top3 = df['top3_finish'].fillna(0).astype(int)
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Winner distribution: {y_winner.value_counts().to_dict()}")
    logger.info(f"Top-3 distribution: {y_top3.value_counts().to_dict()}")
    
    return X, y_winner, y_top3, feature_cols


def create_time_series_splits(df):
    """
    Create train/val/test splits based on years.
    
    Training: 2005-2014
    Validation: 2015-2019
    Test: 2020-2024
    
    Parameters:
    -----------
    df : pd.DataFrame
        Pre-season dataset with Year column
    
    Returns:
    --------
    tuple
        (train_mask, val_mask, test_mask)
    """
    logger.info("Creating time-series splits")
    
    train_mask = df['Year'] <= 2014
    val_mask = (df['Year'] >= 2015) & (df['Year'] <= 2019)
    test_mask = df['Year'] >= 2020
    
    logger.info(f"Train: {train_mask.sum()} samples ({df[train_mask]['Year'].min()}-{df[train_mask]['Year'].max()})")
    logger.info(f"Val: {val_mask.sum()} samples ({df[val_mask]['Year'].min()}-{df[val_mask]['Year'].max()})")
    logger.info(f"Test: {test_mask.sum()} samples ({df[test_mask]['Year'].min()}-{df[test_mask]['Year'].max()})")
    
    return train_mask, val_mask, test_mask


def calculate_topk_accuracy(y_true, y_pred_proba, k=5):
    """
    Calculate top-K accuracy: is the actual positive in top-K predictions?
    
    Parameters:
    -----------
    y_true : array
        True labels
    y_pred_proba : array
        Predicted probabilities
    k : int
        Top K to consider
    
    Returns:
    --------
    float
        Top-K accuracy
    """
    if len(y_pred_proba.shape) == 1:
        # Binary classification
        top_k_indices = np.argsort(y_pred_proba)[-k:]
    else:
        # Multi-class (use positive class)
        top_k_indices = np.argsort(y_pred_proba[:, 1])[-k:]
    
    actual_positives = np.where(y_true == 1)[0]
    
    if len(actual_positives) == 0:
        return 0.0
    
    # How many actual positives are in top-k predictions?
    hits = sum(1 for idx in actual_positives if idx in top_k_indices)
    return hits / len(actual_positives)


def evaluate_model(y_true, y_pred, y_pred_proba, model_name, task_name):
    """
    Evaluate model performance with comprehensive metrics.
    
    Parameters:
    -----------
    y_true : array
        True labels
    y_pred : array
        Predicted labels
    y_pred_proba : array
        Predicted probabilities
    model_name : str
        Name of the model
    task_name : str
        Name of the task (winner or top3)
    
    Returns:
    --------
    dict
        Dictionary of metrics
    """
    # Extract probability for positive class
    if len(y_pred_proba.shape) > 1:
        y_pred_proba_pos = y_pred_proba[:, 1]
    else:
        y_pred_proba_pos = y_pred_proba
    
    metrics = {
        'model': model_name,
        'task': task_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # ROC AUC (only if we have both classes)
    if len(np.unique(y_true)) > 1:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba_pos)
    else:
        metrics['roc_auc'] = 0.0
    
    # Top-K accuracies
    for k in [3, 5, 10]:
        metrics[f'top{k}_accuracy'] = calculate_topk_accuracy(y_true, y_pred_proba_pos, k=k)
    
    logger.info(f"\n{model_name} - {task_name} Metrics:")
    for metric, value in metrics.items():
        if metric not in ['model', 'task']:
            logger.info(f"  {metric}: {value:.4f}")
    
    return metrics


def train_logistic_regression_model(X_train, y_train, X_val, y_val, task_name, class_weight='balanced'):
    """
    Train Logistic Regression model.
    
    Parameters:
    -----------
    X_train, y_train : array
        Training data
    X_val, y_val : array
        Validation data
    task_name : str
        Name of task (winner or top3)
    class_weight : str or dict
        Class weights for imbalanced data
    
    Returns:
    --------
    tuple
        (model, metrics)
    """
    logger.info(f"Training Logistic Regression for {task_name}...")
    
    model = LogisticRegression(
        penalty='l2',
        C=1.0,
        max_iter=1000,
        class_weight=class_weight,
        random_state=42,
        solver='lbfgs'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "Logistic Regression", task_name)
    
    return model, metrics


def train_random_forest_model(X_train, y_train, X_val, y_val, task_name, class_weight='balanced'):
    """
    Train Random Forest model.
    
    Parameters:
    -----------
    X_train, y_train : array
        Training data
    X_val, y_val : array
        Validation data
    task_name : str
        Name of task (winner or top3)
    class_weight : str or dict
        Class weights for imbalanced data
    
    Returns:
    --------
    tuple
        (model, metrics)
    """
    logger.info(f"Training Random Forest for {task_name}...")
    
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "Random Forest", task_name)
    
    return model, metrics


def train_xgboost_model(X_train, y_train, X_val, y_val, task_name, scale_pos_weight=10):
    """
    Train XGBoost model.
    
    Parameters:
    -----------
    X_train, y_train : array
        Training data
    X_val, y_val : array
        Validation data
    task_name : str
        Name of task (winner or top3)
    scale_pos_weight : float
        Weight for positive class (handles imbalance)
    
    Returns:
    --------
    tuple
        (model, metrics)
    """
    logger.info(f"Training XGBoost for {task_name}...")
    
    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Evaluate
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "XGBoost", task_name)
    
    return model, metrics


def extract_feature_importance(model, feature_names, model_name, task_name, top_n=20):
    """
    Extract and log feature importance.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    feature_names : list
        List of feature names
    model_name : str
        Name of model
    task_name : str
        Name of task
    top_n : int
        Number of top features to show
    
    Returns:
    --------
    pd.DataFrame
        Feature importance DataFrame
    """
    logger.info(f"\nExtracting feature importance for {model_name} - {task_name}...")
    
    if hasattr(model, 'coef_'):
        # Logistic Regression
        importances = np.abs(model.coef_[0])
    elif hasattr(model, 'feature_importances_'):
        # Tree-based models
        importances = model.feature_importances_
    else:
        logger.warning(f"Cannot extract feature importance for {model_name}")
        return pd.DataFrame()
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    logger.info(f"\nTop {top_n} features for {model_name} - {task_name}:")
    for idx, row in importance_df.iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    return importance_df


def save_model(model, filepath, model_name, task_name):
    """
    Save trained model to disk.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    filepath : str
        Path to save model
    model_name : str
        Name of model
    task_name : str
        Name of task
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Saved {model_name} ({task_name}) to {filepath}")


def train_all_preseason_models():
    """
    Main training pipeline - train all 6 models (3 for top3, 3 for winner).
    
    Returns:
    --------
    dict
        Results for all models
    """
    logger.info("="*80)
    logger.info("PRE-SEASON MVP PREDICTION MODEL TRAINING")
    logger.info("="*80)
    
    # Load data
    df = load_preseason_data()
    
    # Prepare features and targets
    X, y_winner, y_top3, feature_cols = prepare_features_and_targets(df)
    
    # Create time-series splits
    train_mask, val_mask, test_mask = create_time_series_splits(df)
    
    X_train, y_winner_train, y_top3_train = X[train_mask], y_winner[train_mask], y_top3[train_mask]
    X_val, y_winner_val, y_top3_val = X[val_mask], y_winner[val_mask], y_top3[val_mask]
    X_test, y_winner_test, y_top3_test = X[test_mask], y_winner[test_mask], y_top3[test_mask]
    
    # Scale features
    logger.info("\nScaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    save_model(scaler, 'models/preseason_scaler.pkl', 'Scaler', 'preseason')
    
    results = {}
    
    # ========================================================================
    # TASK 1: Predict Top-3 Finish
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("TASK 1: PREDICTING TOP-3 FINISH")
    logger.info("="*80)
    
    # Calculate class weight for top-3 task
    n_neg = (y_top3_train == 0).sum()
    n_pos = (y_top3_train == 1).sum()
    top3_scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    logger.info(f"Top-3 class balance: {n_pos} positive, {n_neg} negative")
    logger.info(f"Scale pos weight: {top3_scale_pos_weight:.2f}")
    
    # 1. Logistic Regression - Top3
    lr_top3, lr_top3_metrics = train_logistic_regression_model(
        X_train_scaled, y_top3_train, X_val_scaled, y_top3_val, "top3"
    )
    results['lr_top3'] = {
        'model': lr_top3,
        'metrics': lr_top3_metrics,
        'feature_importance': extract_feature_importance(lr_top3, feature_cols, 'Logistic Regression', 'top3')
    }
    save_model(lr_top3, 'models/preseason_lr_top3.pkl', 'Logistic Regression', 'top3')
    
    # 2. Random Forest - Top3
    rf_top3, rf_top3_metrics = train_random_forest_model(
        X_train_scaled, y_top3_train, X_val_scaled, y_top3_val, "top3"
    )
    results['rf_top3'] = {
        'model': rf_top3,
        'metrics': rf_top3_metrics,
        'feature_importance': extract_feature_importance(rf_top3, feature_cols, 'Random Forest', 'top3')
    }
    save_model(rf_top3, 'models/preseason_rf_top3.pkl', 'Random Forest', 'top3')
    
    # 3. XGBoost - Top3
    xgb_top3, xgb_top3_metrics = train_xgboost_model(
        X_train_scaled, y_top3_train, X_val_scaled, y_top3_val, "top3", scale_pos_weight=top3_scale_pos_weight
    )
    results['xgb_top3'] = {
        'model': xgb_top3,
        'metrics': xgb_top3_metrics,
        'feature_importance': extract_feature_importance(xgb_top3, feature_cols, 'XGBoost', 'top3')
    }
    save_model(xgb_top3, 'models/preseason_xgb_top3.pkl', 'XGBoost', 'top3')
    
    # ========================================================================
    # TASK 2: Predict MVP Winner
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("TASK 2: PREDICTING MVP WINNER")
    logger.info("="*80)
    
    # Calculate class weight for winner task
    n_neg = (y_winner_train == 0).sum()
    n_pos = (y_winner_train == 1).sum()
    winner_scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    logger.info(f"Winner class balance: {n_pos} positive, {n_neg} negative")
    logger.info(f"Scale pos weight: {winner_scale_pos_weight:.2f}")
    
    # 4. Logistic Regression - Winner
    lr_winner, lr_winner_metrics = train_logistic_regression_model(
        X_train_scaled, y_winner_train, X_val_scaled, y_winner_val, "winner"
    )
    results['lr_winner'] = {
        'model': lr_winner,
        'metrics': lr_winner_metrics,
        'feature_importance': extract_feature_importance(lr_winner, feature_cols, 'Logistic Regression', 'winner')
    }
    save_model(lr_winner, 'models/preseason_lr_winner.pkl', 'Logistic Regression', 'winner')
    
    # 5. Random Forest - Winner
    rf_winner, rf_winner_metrics = train_random_forest_model(
        X_train_scaled, y_winner_train, X_val_scaled, y_winner_val, "winner"
    )
    results['rf_winner'] = {
        'model': rf_winner,
        'metrics': rf_winner_metrics,
        'feature_importance': extract_feature_importance(rf_winner, feature_cols, 'Random Forest', 'winner')
    }
    save_model(rf_winner, 'models/preseason_rf_winner.pkl', 'Random Forest', 'winner')
    
    # 6. XGBoost - Winner
    xgb_winner, xgb_winner_metrics = train_xgboost_model(
        X_train_scaled, y_winner_train, X_val_scaled, y_winner_val, "winner", scale_pos_weight=winner_scale_pos_weight
    )
    results['xgb_winner'] = {
        'model': xgb_winner,
        'metrics': xgb_winner_metrics,
        'feature_importance': extract_feature_importance(xgb_winner, feature_cols, 'XGBoost', 'winner')
    }
    save_model(xgb_winner, 'models/preseason_xgb_winner.pkl', 'XGBoost', 'winner')
    
    # ========================================================================
    # Model Comparison
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("="*80)
    
    # Create comparison DataFrame
    all_metrics = []
    for key in ['lr_top3', 'rf_top3', 'xgb_top3', 'lr_winner', 'rf_winner', 'xgb_winner']:
        all_metrics.append(results[key]['metrics'])
    
    comparison_df = pd.DataFrame(all_metrics)
    logger.info("\n" + comparison_df.to_string())
    
    # Save comparison
    Path('data/results').mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv('data/results/preseason_model_comparison.csv', index=False)
    logger.info("\nSaved comparison to: data/results/preseason_model_comparison.csv")
    
    # Save feature importance for all models
    for key, model_results in results.items():
        fi_df = model_results['feature_importance']
        if not fi_df.empty:
            fi_df.to_csv(f'data/results/preseason_feature_importance_{key}.csv', index=False)
    
    # ========================================================================
    # Test Set Evaluation
    # ========================================================================
    logger.info("\n" + "="*80)
    logger.info("FINAL TEST SET EVALUATION (2020-2024)")
    logger.info("="*80)
    
    test_results = []
    
    # Evaluate all models on test set
    for model_key, model_data in results.items():
        model = model_data['model']
        task = model_data['metrics']['task']
        model_name = model_data['metrics']['model']
        
        # Get appropriate y_test
        y_test = y_top3_test if task == 'top3' else y_winner_test
        
        # Make predictions
        if model_key.startswith('lr'):
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)
        else:
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)
        
        # Evaluate
        test_metrics = evaluate_model(y_test, y_pred, y_pred_proba, model_name, task)
        test_results.append(test_metrics)
    
    test_comparison_df = pd.DataFrame(test_results)
    logger.info("\n" + test_comparison_df.to_string())
    test_comparison_df.to_csv('data/results/preseason_test_results.csv', index=False)
    
    logger.info("\n" + "="*80)
    logger.info("PRE-SEASON MODEL TRAINING COMPLETE!")
    logger.info("="*80)
    logger.info(f"\n✅ Trained 6 models successfully")
    logger.info(f"✅ Saved all models to models/ directory")
    logger.info(f"✅ Saved comparisons and feature importance to data/results/")
    
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    results = train_all_preseason_models()
    
    print("\n✅ All pre-season models trained successfully!")

