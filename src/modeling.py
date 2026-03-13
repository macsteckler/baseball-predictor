"""
Machine learning modeling module for MVP prediction.
Implements Logistic Regression, Random Forest, and XGBoost classifiers.
"""
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib
from pathlib import Path
import shap
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def load_processed_data(filepath='data/processed/mvp_dataset.csv'):
    """
    Load processed dataset.
    """
    logger.info(f"Loading processed data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} records")
    return df


def prepare_features_and_target(df, config):
    """
    Prepare feature matrix X and target vector y.
    """
    logger.info("Preparing features and target variable")
    
    # Target variable
    target = 'top3_finish'
    
    # Select features - numeric columns that aren't identifiers or target
    exclude_cols = [
        'IDfg', 'Name', 'Team', 'Year', 'League', 
        'mvp_rank', 'mvp_winner', 'top3_finish', 'vote_share',
        'Name_clean', 'Tm', 'lgID', 'league_ID'
    ]
    
    # Get all numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove excluded columns
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    # Handle missing values
    df_clean = df[feature_cols].copy()
    
    # For features, fill NaN with 0 (many stats are null for opposite player type)
    df_clean = df_clean.fillna(0)
    
    # Replace inf values
    df_clean = df_clean.replace([np.inf, -np.inf], 0)
    
    X = df_clean
    y = df[target].fillna(0).astype(int)
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    logger.info(f"Class balance: {y.mean():.4f}")
    
    return X, y, feature_cols


def create_time_series_split(df, config):
    """
    Create train/val/test splits based on time series (years).
    """
    logger.info("Creating time-series splits")
    
    train_end = config['model_training']['train_end_year']
    val_start = config['model_training']['validation_start_year']
    val_end = config['model_training']['validation_end_year']
    test_start = config['model_training']['test_start_year']
    
    train_mask = df['Year'] <= train_end
    val_mask = (df['Year'] >= val_start) & (df['Year'] <= val_end)
    test_mask = df['Year'] >= test_start
    
    logger.info(f"Train: {train_mask.sum()} samples ({df[train_mask]['Year'].min()}-{df[train_mask]['Year'].max()})")
    logger.info(f"Val: {val_mask.sum()} samples ({df[val_mask]['Year'].min()}-{df[val_mask]['Year'].max()})")
    logger.info(f"Test: {test_mask.sum()} samples ({df[test_mask]['Year'].min()}-{df[test_mask]['Year'].max()})")
    
    return train_mask, val_mask, test_mask


def train_logistic_regression(X_train, y_train, X_val, y_val, config):
    """
    Train Logistic Regression model.
    """
    logger.info("Training Logistic Regression...")
    
    # Get hyperparameters from config
    params = config['models']['logistic_regression']
    
    # Train model
    model = LogisticRegression(**params, random_state=config['model_training']['random_state'])
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "Logistic Regression")
    
    return model, metrics


def train_random_forest(X_train, y_train, X_val, y_val, config):
    """
    Train Random Forest model.
    """
    logger.info("Training Random Forest...")
    
    # Get hyperparameters from config
    params = config['models']['random_forest']
    
    # Train model
    model = RandomForestClassifier(**params, random_state=config['model_training']['random_state'])
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "Random Forest")
    
    return model, metrics


def train_xgboost(X_train, y_train, X_val, y_val, config):
    """
    Train XGBoost model.
    """
    logger.info("Training XGBoost...")
    
    # Get hyperparameters from config
    params = config['models']['xgboost'].copy()
    params['random_state'] = config['model_training']['random_state']
    params['eval_metric'] = 'logloss'
    
    # Train model
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    
    metrics = evaluate_model(y_val, y_pred, y_pred_proba, "XGBoost")
    
    return model, metrics


def evaluate_model(y_true, y_pred, y_pred_proba, model_name):
    """
    Evaluate model performance.
    """
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    # ROC AUC (only if we have positive samples)
    if len(np.unique(y_true)) > 1:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    else:
        metrics['roc_auc'] = 0.0
    
    # Top-k accuracy (is actual positive in top-k predictions)
    k = 3
    top_k_indices = np.argsort(y_pred_proba)[-k:]
    actual_positives = np.where(y_true == 1)[0]
    if len(actual_positives) > 0:
        top_k_acc = sum(1 for idx in actual_positives if idx in top_k_indices) / len(actual_positives)
        metrics['top3_accuracy'] = top_k_acc
    else:
        metrics['top3_accuracy'] = 0.0
    
    logger.info(f"\n{model_name} Metrics:")
    for metric, value in metrics.items():
        if metric != 'model':
            logger.info(f"  {metric}: {value:.4f}")
    
    return metrics


def extract_feature_importance(model, feature_names, model_name, top_n=20):
    """
    Extract and display feature importance.
    """
    logger.info(f"\nExtracting feature importance for {model_name}...")
    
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
    
    logger.info(f"\nTop {top_n} features for {model_name}:")
    for idx, row in importance_df.iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    return importance_df


def save_model(model, filepath):
    """
    Save trained model to disk.
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath)
    logger.info(f"Saved model to {filepath}")


def train_all_models(config):
    """
    Main training pipeline - train all three models.
    """
    logger.info("="*60)
    logger.info("Starting model training pipeline")
    logger.info("="*60)
    
    # Load data
    df = load_processed_data('data/processed/mvp_dataset.csv')
    
    # Prepare features and target
    X, y, feature_cols = prepare_features_and_target(df, config)
    
    # Create time-series splits
    train_mask, val_mask, test_mask = create_time_series_split(df, config)
    
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrame for tree models
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
    X_val_scaled_df = pd.DataFrame(X_val_scaled, columns=feature_cols, index=X_val.index)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)
    
    # Train models
    results = {}
    
    # 1. Logistic Regression
    lr_model, lr_metrics = train_logistic_regression(
        X_train_scaled, y_train.values, X_val_scaled, y_val.values, config
    )
    results['logistic_regression'] = {
        'model': lr_model,
        'metrics': lr_metrics,
        'feature_importance': extract_feature_importance(lr_model, feature_cols, 'Logistic Regression')
    }
    save_model(lr_model, 'models/logistic_regression.pkl')
    
    # 2. Random Forest
    rf_model, rf_metrics = train_random_forest(
        X_train_scaled_df, y_train, X_val_scaled_df, y_val, config
    )
    results['random_forest'] = {
        'model': rf_model,
        'metrics': rf_metrics,
        'feature_importance': extract_feature_importance(rf_model, feature_cols, 'Random Forest')
    }
    save_model(rf_model, 'models/random_forest.pkl')
    
    # 3. XGBoost
    xgb_model, xgb_metrics = train_xgboost(
        X_train_scaled_df, y_train, X_val_scaled_df, y_val, config
    )
    results['xgboost'] = {
        'model': xgb_model,
        'metrics': xgb_metrics,
        'feature_importance': extract_feature_importance(xgb_model, feature_cols, 'XGBoost')
    }
    save_model(xgb_model, 'models/xgboost.pkl')
    
    # Save scaler
    save_model(scaler, 'models/scaler.pkl')
    
    # Compare models
    logger.info("\n" + "="*60)
    logger.info("MODEL COMPARISON")
    logger.info("="*60)
    
    comparison_df = pd.DataFrame([
        results['logistic_regression']['metrics'],
        results['random_forest']['metrics'],
        results['xgboost']['metrics']
    ])
    
    logger.info("\n" + comparison_df.to_string())
    
    # Save comparison
    Path('data/results').mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv('data/results/model_comparison.csv', index=False)
    
    # Save feature importance
    for model_name, model_results in results.items():
        fi_df = model_results['feature_importance']
        if not fi_df.empty:
            fi_df.to_csv(f'data/results/feature_importance_{model_name}.csv', index=False)
    
    # Test on holdout test set
    logger.info("\n" + "="*60)
    logger.info("FINAL TEST SET EVALUATION")
    logger.info("="*60)
    
    for model_name, model_results in results.items():
        model = model_results['model']
        if model_name == 'logistic_regression':
            y_test_pred = model.predict(X_test_scaled)
            y_test_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_test_pred = model.predict(X_test_scaled_df)
            y_test_proba = model.predict_proba(X_test_scaled_df)[:, 1]
        
        test_metrics = evaluate_model(y_test.values, y_test_pred, y_test_proba, f"{model_name} (TEST)")
    
    logger.info("\n" + "="*60)
    logger.info("Training complete!")
    logger.info("="*60)
    
    return results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging, load_config
    
    setup_logging()
    config = load_config('/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/config.yaml')
    
    results = train_all_models(config)

