"""
Pre-Season Data Processing Module
Creates projection-like training data for pre-season MVP prediction.

This module generates features that simulate what we know BEFORE a season starts:
- Historical performance averages (3-year weighted)
- Trajectory indicators (improving vs declining)
- Age curve adjustments
- Team context projections
- Stability/consistency metrics
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats

logger = logging.getLogger(__name__)


def load_historical_data(data_dir='data/processed'):
    """
    Load processed historical data.
    
    Returns:
    --------
    pd.DataFrame
        Complete historical dataset
    """
    logger.info(f"Loading historical data from {data_dir}")
    
    df = pd.read_csv(f"{data_dir}/mvp_dataset.csv")
    
    logger.info(f"Loaded {len(df)} player-seasons from {df['Year'].min()}-{df['Year'].max()}")
    
    return df


def get_player_history(df, player_name, team, target_year, years_back=3):
    """
    Get a player's performance history for the years before target_year.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Complete dataset
    player_name : str
        Player name
    team : str
        Team abbreviation
    target_year : int
        Year we're projecting FOR
    years_back : int
        How many previous years to look back
    
    Returns:
    --------
    pd.DataFrame
        Player's history (years_back rows)
    """
    start_year = target_year - years_back
    end_year = target_year - 1
    
    history = df[
        (df['Name'] == player_name) & 
        (df['Year'] >= start_year) & 
        (df['Year'] <= end_year)
    ].copy()
    
    # Sort by year
    history = history.sort_values('Year')
    
    return history


def calculate_weighted_average(history_df, weight_scheme='exponential'):
    """
    Calculate weighted average of player's recent performance.
    More recent years are weighted more heavily.
    
    Parameters:
    -----------
    history_df : pd.DataFrame
        Player history (multiple years)
    weight_scheme : str
        'exponential' (most recent gets highest weight) or 'linear'
    
    Returns:
    --------
    pd.Series
        Weighted averages of all numeric columns
    """
    if len(history_df) == 0:
        return pd.Series()
    
    if len(history_df) == 1:
        # Only one year, just use it
        return history_df.iloc[0]
    
    # Calculate weights
    n = len(history_df)
    if weight_scheme == 'exponential':
        # Most recent year gets highest weight
        # e.g., for 3 years: [0.14, 0.29, 0.57] (50%, 30%, 20% approximately)
        weights = np.array([2**i for i in range(n)])
        weights = weights / weights.sum()
    elif weight_scheme == 'linear':
        # Linear weights
        weights = np.arange(1, n+1)
        weights = weights / weights.sum()
    else:
        # Equal weights (simple average)
        weights = np.ones(n) / n
    
    # Calculate weighted average for numeric columns
    numeric_cols = history_df.select_dtypes(include=[np.number]).columns
    weighted_avg = pd.Series(dtype=float)
    
    for col in numeric_cols:
        values = history_df[col].values
        weighted_avg[col] = np.average(values, weights=weights)
    
    # For non-numeric columns, take most recent
    for col in history_df.columns:
        if col not in numeric_cols:
            weighted_avg[col] = history_df.iloc[-1][col]
    
    return weighted_avg


def calculate_trajectory_features(history_df):
    """
    Calculate trajectory/trend indicators from player history.
    
    Features:
    - Year-over-year delta (most recent change)
    - 3-year slope for key stats
    - Is player improving or declining?
    - Distance from career high
    
    Parameters:
    -----------
    history_df : pd.DataFrame
        Player history (multiple years)
    
    Returns:
    --------
    dict
        Trajectory features
    """
    traj_features = {}
    
    if len(history_df) < 2:
        # Not enough history for trends
        return {
            'yoy_war_delta': 0,
            'yoy_hr_delta': 0,
            'yoy_ops_delta': 0,
            'war_slope': 0,
            'hr_slope': 0,
            'ops_slope': 0,
            'war_trend': 0,  # -1 declining, 0 flat, 1 improving
            'games_consistency': 1.0,
            'war_from_peak': 0
        }
    
    # Sort by year
    history_df = history_df.sort_values('Year')
    
    # Year-over-year deltas (most recent vs previous)
    if 'WAR' in history_df.columns and len(history_df) >= 2:
        recent_war = history_df.iloc[-1]['WAR']
        prev_war = history_df.iloc[-2]['WAR']
        traj_features['yoy_war_delta'] = recent_war - prev_war
    else:
        traj_features['yoy_war_delta'] = 0
    
    if 'HR' in history_df.columns and len(history_df) >= 2:
        recent_hr = history_df.iloc[-1]['HR']
        prev_hr = history_df.iloc[-2]['HR']
        traj_features['yoy_hr_delta'] = recent_hr - prev_hr
    else:
        traj_features['yoy_hr_delta'] = 0
    
    if 'OPS' in history_df.columns and len(history_df) >= 2:
        recent_ops = history_df.iloc[-1]['OPS']
        prev_ops = history_df.iloc[-2]['OPS']
        traj_features['yoy_ops_delta'] = recent_ops - prev_ops
    else:
        traj_features['yoy_ops_delta'] = 0
    
    # Calculate slopes (linear regression over available years)
    years = np.arange(len(history_df))
    
    for stat in ['WAR', 'HR', 'OPS']:
        if stat in history_df.columns:
            values = history_df[stat].values
            if len(values) >= 2 and not np.all(np.isnan(values)):
                try:
                    slope, _, _, _, _ = stats.linregress(years, values)
                    traj_features[f'{stat.lower()}_slope'] = slope
                except:
                    traj_features[f'{stat.lower()}_slope'] = 0
            else:
                traj_features[f'{stat.lower()}_slope'] = 0
        else:
            traj_features[f'{stat.lower()}_slope'] = 0
    
    # Overall trend classification
    if 'WAR' in history_df.columns:
        war_slope = traj_features['war_slope']
        if war_slope > 0.5:
            traj_features['war_trend'] = 1  # Improving
        elif war_slope < -0.5:
            traj_features['war_trend'] = -1  # Declining
        else:
            traj_features['war_trend'] = 0  # Flat/stable
    else:
        traj_features['war_trend'] = 0
    
    # Games played consistency (coefficient of variation)
    if 'G' in history_df.columns:
        games = history_df['G'].values
        if len(games) >= 2 and games.std() > 0:
            cv = games.std() / games.mean()
            traj_features['games_consistency'] = 1 / (1 + cv)  # Higher = more consistent
        else:
            traj_features['games_consistency'] = 1.0
    else:
        traj_features['games_consistency'] = 1.0
    
    # Distance from peak (how far below career high WAR)
    if 'WAR' in history_df.columns:
        peak_war = history_df['WAR'].max()
        recent_war = history_df.iloc[-1]['WAR']
        traj_features['war_from_peak'] = recent_war - peak_war  # Negative if below peak
    else:
        traj_features['war_from_peak'] = 0
    
    return traj_features


def calculate_age_features(age):
    """
    Calculate age-related features.
    
    Players typically:
    - Enter prime: 25-27
    - Peak: 27-30
    - Decline: 30+
    
    Parameters:
    -----------
    age : float
        Player age
    
    Returns:
    --------
    dict
        Age features
    """
    age_features = {}
    
    if pd.isna(age):
        return {
            'age': 28,  # Default to prime age
            'age_squared': 784,
            'distance_from_peak': 0,
            'is_early_career': 0,
            'is_prime': 1,
            'is_decline': 0,
            'age_adjustment_factor': 1.0
        }
    
    age_features['age'] = age
    age_features['age_squared'] = age ** 2
    
    # Distance from peak age (27-28)
    peak_age = 27.5
    age_features['distance_from_peak'] = abs(age - peak_age)
    
    # Age buckets
    age_features['is_early_career'] = 1 if age < 25 else 0
    age_features['is_prime'] = 1 if 25 <= age <= 32 else 0
    age_features['is_decline'] = 1 if age > 32 else 0
    
    # Age adjustment factor (for scaling projections)
    if age <= 25:
        age_features['age_adjustment_factor'] = 1.03  # Young, likely to improve
    elif age <= 28:
        age_features['age_adjustment_factor'] = 1.00  # Peak years
    elif age <= 32:
        age_features['age_adjustment_factor'] = 0.97  # Slight decline
    elif age <= 35:
        age_features['age_adjustment_factor'] = 0.93  # Notable decline
    else:
        age_features['age_adjustment_factor'] = 0.88  # Significant decline
    
    return age_features


def calculate_stability_features(history_df):
    """
    Calculate stability/consistency metrics from player history.
    
    Features:
    - Standard deviation of key stats
    - Coefficient of variation
    - Injury risk indicator (games played variance)
    
    Parameters:
    -----------
    history_df : pd.DataFrame
        Player history
    
    Returns:
    --------
    dict
        Stability features
    """
    stability_features = {}
    
    if len(history_df) < 2:
        # Not enough history
        return {
            'war_std': 0,
            'war_cv': 0,
            'hr_std': 0,
            'ops_std': 0,
            'games_std': 0,
            'stability_score': 1.0
        }
    
    # Standard deviations
    for stat in ['WAR', 'HR', 'OPS', 'G']:
        col_name = stat if stat != 'G' else 'G'
        if col_name in history_df.columns:
            std = history_df[col_name].std()
            stability_features[f'{stat.lower()}_std'] = std if not np.isnan(std) else 0
        else:
            stability_features[f'{stat.lower()}_std'] = 0
    
    # Coefficient of variation for WAR (normalized stability)
    if 'WAR' in history_df.columns:
        war_mean = history_df['WAR'].mean()
        war_std = history_df['WAR'].std()
        if war_mean > 0 and not np.isnan(war_std):
            stability_features['war_cv'] = war_std / war_mean
        else:
            stability_features['war_cv'] = 0
    else:
        stability_features['war_cv'] = 0
    
    # Overall stability score (lower CV = higher stability)
    cv = stability_features['war_cv']
    stability_features['stability_score'] = 1 / (1 + cv) if cv >= 0 else 1.0
    
    return stability_features


def project_team_context(history_df, target_year):
    """
    Project team context for upcoming season.
    
    Uses previous year's team performance with regression to mean.
    
    Parameters:
    -----------
    history_df : pd.DataFrame
        Player history
    target_year : int
        Year to project
    
    Returns:
    --------
    dict
        Projected team features
    """
    team_features = {}
    
    if len(history_df) == 0:
        # No history
        return {
            'projected_team_wins': 81,
            'projected_team_win_pct': 0.500,
            'projected_playoff_prob': 0,
            'team_trajectory': 0,
            'prev_playoff_appearance': 0
        }
    
    # Use most recent year's team
    recent = history_df.iloc[-1]
    
    # Previous year's wins
    prev_wins = recent.get('team_wins', 81)
    
    # Regression to mean (80% current, 20% toward league average 81 wins)
    projected_wins = prev_wins * 0.8 + 81 * 0.2
    team_features['projected_team_wins'] = projected_wins
    team_features['projected_team_win_pct'] = projected_wins / 162
    
    # Playoff probability (simplified)
    if projected_wins >= 90:
        team_features['projected_playoff_prob'] = 0.8
    elif projected_wins >= 85:
        team_features['projected_playoff_prob'] = 0.5
    else:
        team_features['projected_playoff_prob'] = 0.2
    
    # Team trajectory (if we have multiple years)
    if len(history_df) >= 2:
        older_wins = history_df.iloc[-2].get('team_wins', 81)
        team_features['team_trajectory'] = projected_wins - older_wins
    else:
        team_features['team_trajectory'] = 0
    
    # Previous playoff appearance
    team_features['prev_playoff_appearance'] = recent.get('playoff_appearance', 0)
    
    return team_features


def add_era_features(target_year):
    """
    Add era indicator features.
    
    Parameters:
    -----------
    target_year : int
        Year to project
    
    Returns:
    --------
    dict
        Era features
    """
    era_features = {}
    
    if target_year <= 2009:
        era_features['era_steroid'] = 1
        era_features['era_post_steroid'] = 0
        era_features['era_modern'] = 0
    elif target_year <= 2019:
        era_features['era_steroid'] = 0
        era_features['era_post_steroid'] = 1
        era_features['era_modern'] = 0
    else:
        era_features['era_steroid'] = 0
        era_features['era_post_steroid'] = 0
        era_features['era_modern'] = 1
    
    return era_features


def create_preseason_training_data(df, target_year, years_back=3):
    """
    Create training data for a specific year using only data available before that year.
    
    This simulates the pre-season prediction scenario:
    - Uses only previous years' data (years_back years)
    - Creates projection features
    - Labels with actual outcomes from target_year
    
    Parameters:
    -----------
    df : pd.DataFrame
        Complete historical dataset
    target_year : int
        Year to create training data FOR (e.g., 2019)
    years_back : int
        How many previous years to use for projections
    
    Returns:
    --------
    pd.DataFrame
        Pre-season training data for target_year
    """
    logger.info(f"Creating pre-season training data for {target_year} using {years_back} years lookback")
    
    # Get actual outcomes for target year (for labels)
    target_year_data = df[df['Year'] == target_year].copy()
    
    logger.info(f"Found {len(target_year_data)} players in {target_year}")
    
    # For each player in target year, create projection features
    projection_rows = []
    
    for idx, player_row in target_year_data.iterrows():
        player_name = player_row['Name']
        team = player_row['Team']
        
        # Get player's history
        history = get_player_history(df, player_name, team, target_year, years_back)
        
        if len(history) == 0:
            # Player has no history (rookie or data gap) - skip
            continue
        
        # 1. Base projection (weighted average of recent years)
        projection = calculate_weighted_average(history, weight_scheme='exponential')
        
        # Convert to dict to avoid SettingWithCopyWarning
        projection_dict = projection.to_dict() if hasattr(projection, 'to_dict') else dict(projection)
        
        # 2. Add trajectory features
        traj_features = calculate_trajectory_features(history)
        for key, value in traj_features.items():
            projection_dict[f'traj_{key}'] = value
        
        # 3. Add age features
        age = history.iloc[-1]['Age'] if 'Age' in history.columns else 28
        age_features = calculate_age_features(age)
        for key, value in age_features.items():
            projection_dict[f'age_feat_{key}'] = value
        
        # 4. Add stability features
        stability_features = calculate_stability_features(history)
        for key, value in stability_features.items():
            projection_dict[f'stability_{key}'] = value
        
        # 5. Add projected team context
        team_features = project_team_context(history, target_year)
        for key, value in team_features.items():
            projection_dict[f'team_{key}'] = value
        
        # 6. Add era features
        era_features = add_era_features(target_year)
        for key, value in era_features.items():
            projection_dict[key] = value
        
        # 7. Apply age adjustment to performance stats
        age_adj_factor = age_features['age_adjustment_factor']
        performance_stats = ['WAR', 'HR', 'RBI', 'R', 'H', 'SB', 'W', 'SO', 'IP']
        for stat in performance_stats:
            if stat in projection_dict:
                projection_dict[stat] = projection_dict[stat] * age_adj_factor
        
        # 8. Keep target variables from actual target year
        projection_dict['mvp_winner'] = player_row['mvp_winner']
        projection_dict['top3_finish'] = player_row['top3_finish']
        projection_dict['mvp_rank'] = player_row['mvp_rank']
        projection_dict['vote_share'] = player_row['vote_share']
        
        # 9. Keep identifiers
        projection_dict['Name'] = player_name
        projection_dict['Year'] = target_year
        projection_dict['Team'] = player_row['Team']
        projection_dict['League'] = player_row['League']
        
        projection_rows.append(projection_dict)
    
    # Combine into DataFrame
    preseason_df = pd.DataFrame(projection_rows)
    
    logger.info(f"Created {len(preseason_df)} projections for {target_year}")
    
    if len(preseason_df) > 0:
        logger.info(f"MVP winners: {preseason_df['mvp_winner'].sum()}")
        logger.info(f"Top-3 finishers: {preseason_df['top3_finish'].sum()}")
    else:
        logger.warning(f"No projections created for {target_year} - skipping")
    
    return preseason_df


def create_full_preseason_dataset(start_year=2005, end_year=2024, years_back=3):
    """
    Create complete pre-season training dataset for multiple years.
    
    Parameters:
    -----------
    start_year : int
        First year to create projections for (need years_back years before this)
    end_year : int
        Last year to create projections for
    years_back : int
        How many previous years to use for each projection
    
    Returns:
    --------
    pd.DataFrame
        Complete pre-season training dataset
    """
    logger.info("="*60)
    logger.info(f"Creating full pre-season dataset: {start_year}-{end_year}")
    logger.info(f"Using {years_back}-year lookback")
    logger.info("="*60)
    
    # Load historical data
    df = load_historical_data()
    
    # Create projections for each year
    all_projections = []
    
    for year in range(start_year, end_year + 1):
        logger.info(f"\nProcessing {year}...")
        
        year_projections = create_preseason_training_data(df, year, years_back)
        
        if len(year_projections) > 0:
            all_projections.append(year_projections)
    
    # Combine all years
    full_dataset = pd.concat(all_projections, ignore_index=True)
    
    logger.info("\n" + "="*60)
    logger.info("Pre-Season Dataset Summary")
    logger.info("="*60)
    logger.info(f"Total projections: {len(full_dataset)}")
    logger.info(f"Years covered: {full_dataset['Year'].min()}-{full_dataset['Year'].max()}")
    logger.info(f"Total MVP winners: {full_dataset['mvp_winner'].sum()}")
    logger.info(f"Total top-3 finishers: {full_dataset['top3_finish'].sum()}")
    logger.info(f"Features: {len(full_dataset.columns)}")
    
    # Save to disk
    output_file = 'data/processed/mvp_preseason_dataset.csv'
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    full_dataset.to_csv(output_file, index=False)
    logger.info(f"\nSaved to: {output_file}")
    
    return full_dataset


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/Users/macsteckler/Desktop/Code Scripts/baseball-predictor/src')
    from utils import setup_logging
    
    setup_logging()
    
    # Create full pre-season dataset
    dataset = create_full_preseason_dataset(
        start_year=2005,  # Start from 2005 (allows 3-year lookback from 2002-2004)
        end_year=2024,
        years_back=3
    )
    
    print("\n✅ Pre-season dataset created successfully!")

