"""
Utility functions for MLB MVP prediction model.
"""
import yaml
import logging
from pathlib import Path
import pandas as pd
import numpy as np


def setup_logging(log_level=logging.INFO):
    """
    Set up logging configuration.
    
    Parameters:
    -----------
    log_level : int
        Logging level (e.g., logging.INFO, logging.DEBUG)
    """
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def load_config(config_path='config.yaml'):
    """
    Load configuration from YAML file.
    
    Parameters:
    -----------
    config_path : str
        Path to config file
        
    Returns:
    --------
    dict
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_project_root():
    """
    Get the project root directory.
    
    Returns:
    --------
    Path
        Path to project root
    """
    return Path(__file__).parent.parent


def ensure_dir(directory):
    """
    Ensure a directory exists, create if it doesn't.
    
    Parameters:
    -----------
    directory : str or Path
        Directory path
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def save_dataframe(df, filepath, index=False):
    """
    Save a DataFrame to CSV with logging.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    filepath : str or Path
        Output file path
    index : bool
        Whether to save index
    """
    logger = logging.getLogger(__name__)
    ensure_dir(Path(filepath).parent)
    df.to_csv(filepath, index=index)
    logger.info(f"Saved DataFrame with {len(df)} rows to {filepath}")


def load_dataframe(filepath):
    """
    Load a DataFrame from CSV with logging.
    
    Parameters:
    -----------
    filepath : str or Path
        Input file path
        
    Returns:
    --------
    pd.DataFrame
        Loaded DataFrame
    """
    logger = logging.getLogger(__name__)
    df = pd.read_csv(filepath)
    logger.info(f"Loaded DataFrame with {len(df)} rows from {filepath}")
    return df


def get_league_leaders(df, stat_column, league_column='League', top_n=3):
    """
    Identify league leaders for a given statistic.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with player statistics
    stat_column : str
        Column name for the statistic
    league_column : str
        Column name for league (AL/NL)
    top_n : int
        Number of top players to identify
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with league leader flags
    """
    df = df.copy()
    df[f'is_top{top_n}_{stat_column}'] = False
    
    for league in df[league_column].unique():
        league_mask = df[league_column] == league
        top_players = df.loc[league_mask].nlargest(top_n, stat_column).index
        df.loc[top_players, f'is_top{top_n}_{stat_column}'] = True
    
    return df


def calculate_top_k_accuracy(y_true, y_pred_proba, k=3):
    """
    Calculate top-k accuracy for MVP predictions.
    
    Parameters:
    -----------
    y_true : array-like
        True labels (1 for actual MVP, 0 otherwise)
    y_pred_proba : array-like
        Predicted probabilities
    k : int
        Number of top predictions to consider
        
    Returns:
    --------
    float
        Top-k accuracy score
    """
    # Get indices of actual positive cases
    actual_positives = np.where(y_true == 1)[0]
    
    # Get top k predictions
    top_k_indices = np.argsort(y_pred_proba)[-k:]
    
    # Check if any actual positive is in top k
    correct = 0
    for actual_idx in actual_positives:
        if actual_idx in top_k_indices:
            correct += 1
    
    if len(actual_positives) == 0:
        return 0.0
    
    return correct / len(actual_positives)


def print_feature_importance(feature_names, importances, top_n=20):
    """
    Print feature importance in a formatted table.
    
    Parameters:
    -----------
    feature_names : list
        List of feature names
    importances : array-like
        Feature importance values
    top_n : int
        Number of top features to display
    """
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(top_n)
    
    print(f"\nTop {top_n} Most Important Features:")
    print("=" * 60)
    for idx, row in importance_df.iterrows():
        print(f"{row['Feature']:.<40} {row['Importance']:.4f}")
    print("=" * 60)
    
    return importance_df

