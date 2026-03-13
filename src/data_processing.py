"""
Data processing and feature engineering module for MLB MVP prediction model.
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def load_raw_data(data_dir='data/raw'):
    """
    Load all raw data files.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing raw data files
        
    Returns:
    --------
    dict
        Dictionary with all loaded DataFrames
    """
    logger.info(f"Loading raw data from {data_dir}")
    
    hitters = pd.read_csv(f"{data_dir}/hitters.csv")
    pitchers = pd.read_csv(f"{data_dir}/pitchers.csv")
    standings = pd.read_csv(f"{data_dir}/standings.csv")
    mvp_voting = pd.read_csv(f"{data_dir}/mvp_voting.csv")
    
    logger.info(f"Loaded: {len(hitters)} hitters, {len(pitchers)} pitchers, " 
                f"{len(standings)} team-years, {len(mvp_voting)} MVP records")
    
    return {
        'hitters': hitters,
        'pitchers': pitchers,
        'standings': standings,
        'mvp_voting': mvp_voting
    }


def standardize_team_names(df, team_column='Team'):
    """
    Standardize team abbreviations across datasets.
    """
    # Common team name mappings
    team_mapping = {
        'ARI': 'ARI', 'ATL': 'ATL', 'BAL': 'BAL', 'BOS': 'BOS',
        'CHC': 'CHC', 'CHW': 'CHW', 'CIN': 'CIN', 'CLE': 'CLE',
        'COL': 'COL', 'DET': 'DET', 'HOU': 'HOU', 'KCR': 'KCR', 'KC': 'KCR',
        'LAA': 'LAA', 'LAD': 'LAD', 'MIA': 'MIA', 'FLA': 'MIA',
        'MIL': 'MIL', 'MIN': 'MIN', 'NYM': 'NYM', 'NYY': 'NYY',
        'OAK': 'OAK', 'PHI': 'PHI', 'PIT': 'PIT', 'SDP': 'SDP', 'SD': 'SDP',
        'SEA': 'SEA', 'SFG': 'SFG', 'SF': 'SFG', 'STL': 'STL',
        'TBR': 'TBR', 'TBD': 'TBR', 'TB': 'TBR',
        'TEX': 'TEX', 'TOR': 'TOR', 'WSN': 'WSN', 'WAS': 'WSN', 'MON': 'WSN'
    }
    
    if team_column in df.columns:
        df[team_column] = df[team_column].map(lambda x: team_mapping.get(x, x) if pd.notna(x) else x)
    
    return df


def prepare_standings_data(standings):
    """
    Prepare team standings data for merging.
    """
    logger.info("Preparing standings data")
    
    # Select and rename relevant columns
    standings_clean = standings.copy()
    
    # Determine league from team or division
    if 'Lg' in standings_clean.columns:
        standings_clean['League'] = standings_clean['Lg']
    
    # Key columns we need
    key_cols = ['Year', 'Tm', 'W', 'L']
    available_cols = [col for col in key_cols if col in standings_clean.columns]
    
    if 'Tm' in standings_clean.columns:
        standings_clean = standings_clean.rename(columns={'Tm': 'Team'})
    
    # Calculate win percentage
    if 'W' in standings_clean.columns and 'L' in standings_clean.columns:
        standings_clean['team_wins'] = standings_clean['W']
        standings_clean['team_losses'] = standings_clean['L']
        standings_clean['team_win_pct'] = standings_clean['W'] / (standings_clean['W'] + standings_clean['L'])
    
    # Playoff appearance
    if 'Playoffs' in standings_clean.columns:
        standings_clean['playoff_appearance'] = standings_clean['Playoffs'].notna().astype(int)
    else:
        standings_clean['playoff_appearance'] = 0
    
    # Division finish (extract number from DivRank or other column)
    if 'GB' in standings_clean.columns:
        # Teams with GB=0 or GB='--' are division winners
        standings_clean['division_finish'] = standings_clean.apply(
            lambda row: 1 if pd.isna(row.get('GB')) or row.get('GB') == '--' or row.get('GB') == 0 else 2,
            axis=1
        )
    else:
        standings_clean['division_finish'] = 1  # Default
    
    standings_clean = standardize_team_names(standings_clean, 'Team')
    
    select_cols = ['Year', 'Team', 'League', 'team_wins', 'team_losses', 
                   'team_win_pct', 'playoff_appearance', 'division_finish']
    select_cols = [col for col in select_cols if col in standings_clean.columns]
    
    return standings_clean[select_cols].drop_duplicates()


def infer_league_from_team(team):
    """
    Infer league (AL/NL) from team abbreviation.
    """
    AL_TEAMS = ['BAL', 'BOS', 'CHW', 'CLE', 'DET', 'HOU', 'KCR', 'KC', 'LAA', 
                'MIN', 'NYY', 'OAK', 'SEA', 'TBR', 'TBD', 'TB', 'TEX', 'TOR']
    NL_TEAMS = ['ARI', 'ATL', 'CHC', 'CIN', 'COL', 'LAD', 'MIA', 'FLA', 'MIL', 
                'NYM', 'PHI', 'PIT', 'SDP', 'SD', 'SFG', 'SF', 'STL', 'WSN', 'WAS', 'MON']
    
    if pd.isna(team):
        return None
    
    team = str(team).upper()
    
    if team in AL_TEAMS:
        return 'AL'
    elif team in NL_TEAMS:
        return 'NL'
    else:
        # Special cases - HOU moved from NL to AL in 2013
        return None


def merge_with_team_data(players_df, standings_df):
    """
    Merge player data with team standings.
    """
    logger.info(f"Merging {len(players_df)} players with team data")
    
    # Standardize team names in both datasets
    players_df = standardize_team_names(players_df, 'Team')
    
    # Infer league if not present
    if 'League' not in players_df.columns:
        players_df['League'] = players_df['Team'].apply(infer_league_from_team)
    
    # Merge with standings (only on Year and Team since standings don't have League)
    merge_cols = ['Year', 'Team']
    merged = players_df.merge(
        standings_df,
        on=merge_cols,
        how='left'
    )
    
    logger.info(f"After merge: {len(merged)} player-seasons")
    
    return merged


def merge_with_mvp_voting(players_df, mvp_voting_df):
    """
    Merge player data with MVP voting results.
    """
    logger.info(f"Merging with MVP voting data")
    
    # Standardize names for matching
    players_df['Name_clean'] = players_df['Name'].str.strip().str.replace('  ', ' ')
    mvp_voting_df['Name_clean'] = mvp_voting_df['Name'].str.strip().str.replace('  ', ' ')
    
    # Merge on Year, Name, and League
    merged = players_df.merge(
        mvp_voting_df[['Year', 'League', 'Name_clean', 'mvp_rank', 'mvp_winner', 
                       'top3_finish', 'vote_share']],
        on=['Year', 'League', 'Name_clean'],
        how='left'
    )
    
    # Fill NaN values for players who didn't receive MVP votes
    merged['mvp_rank'] = merged['mvp_rank'].fillna(999)
    merged['mvp_winner'] = merged['mvp_winner'].fillna(0).astype(int)
    merged['top3_finish'] = merged['top3_finish'].fillna(0).astype(int)
    merged['vote_share'] = merged['vote_share'].fillna(0.0)
    
    merged = merged.drop('Name_clean', axis=1)
    
    logger.info(f"MVP winners in dataset: {merged['mvp_winner'].sum()}")
    logger.info(f"Top-3 finishers in dataset: {merged['top3_finish'].sum()}")
    
    return merged


def create_derived_features_hitters(df):
    """
    Create derived features for hitters.
    """
    logger.info("Creating derived features for hitters")
    
    df = df.copy()
    
    # Round number flags
    if 'HR' in df.columns:
        df['hr_30_plus'] = (df['HR'] >= 30).astype(int)
    if 'RBI' in df.columns:
        df['rbi_100_plus'] = (df['RBI'] >= 100).astype(int)
    if 'AVG' in df.columns:
        df['avg_300_plus'] = (df['AVG'] >= 0.300).astype(int)
    if 'SB' in df.columns and 'HR' in df.columns:
        df['30_30_club'] = ((df['HR'] >= 30) & (df['SB'] >= 30)).astype(int)
    
    # League leaders (per year and league)
    for stat in ['HR', 'RBI', 'AVG', 'WAR', 'OPS']:
        if stat in df.columns:
            df[f'is_leader_{stat}'] = False
            for year in df['Year'].unique():
                for league in df['League'].unique():
                    mask = (df['Year'] == year) & (df['League'] == league)
                    if mask.sum() > 0:
                        max_val = df.loc[mask, stat].max()
                        df.loc[mask & (df[stat] == max_val), f'is_leader_{stat}'] = True
            df[f'is_leader_{stat}'] = df[f'is_leader_{stat}'].astype(int)
    
    # Triple crown contender (top 3 in AVG, HR, RBI)
    if all(col in df.columns for col in ['AVG', 'HR', 'RBI']):
        df['triple_crown_contender'] = 0
        for year in df['Year'].unique():
            for league in df['League'].unique():
                mask = (df['Year'] == year) & (df['League'] == league)
                if mask.sum() > 0:
                    # Check if player is in top 3 for all three stats
                    for stat in ['AVG', 'HR', 'RBI']:
                        top3 = df.loc[mask].nlargest(3, stat).index
                        df.loc[top3, f'top3_{stat}'] = 1
        
        # Player is contender if in top 3 for at least 2 of 3 stats
        if all(f'top3_{stat}' in df.columns for stat in ['AVG', 'HR', 'RBI']):
            df['triple_crown_contender'] = (
                df['top3_AVG'].fillna(0) + 
                df['top3_HR'].fillna(0) + 
                df['top3_RBI'].fillna(0)
            ) >= 2
            df['triple_crown_contender'] = df['triple_crown_contender'].astype(int)
    
    return df


def create_derived_features_pitchers(df):
    """
    Create derived features for pitchers.
    """
    logger.info("Creating derived features for pitchers")
    
    df = df.copy()
    
    # Round number flags
    if 'W' in df.columns:
        df['wins_20_plus'] = (df['W'] >= 20).astype(int)
    if 'SO' in df.columns:
        df['so_200_plus'] = (df['SO'] >= 200).astype(int)
    if 'ERA' in df.columns:
        df['era_below_2_50'] = (df['ERA'] < 2.50).astype(int)
    if 'IP' in df.columns:
        df['workhorse'] = (df['IP'] >= 240).astype(int)
    
    # League leaders
    for stat in ['W', 'ERA', 'SO', 'WAR', 'WHIP']:
        if stat in df.columns:
            df[f'is_leader_{stat}'] = False
            for year in df['Year'].unique():
                for league in df['League'].unique():
                    mask = (df['Year'] == year) & (df['League'] == league)
                    if mask.sum() > 0:
                        if stat == 'ERA' or stat == 'WHIP':
                            # Lower is better
                            min_val = df.loc[mask, stat].min()
                            df.loc[mask & (df[stat] == min_val), f'is_leader_{stat}'] = True
                        else:
                            # Higher is better
                            max_val = df.loc[mask, stat].max()
                            df.loc[mask & (df[stat] == max_val), f'is_leader_{stat}'] = True
            df[f'is_leader_{stat}'] = df[f'is_leader_{stat}'].astype(int)
    
    return df


def select_model_features():
    """
    Define which features to use in the model.
    """
    # Universal features (both hitters and pitchers)
    universal_features = [
        'Year', 'League', 'player_type',
        'team_wins', 'team_win_pct', 'playoff_appearance', 'division_finish',
        'WAR', 'Age'
    ]
    
    # Hitter-specific features
    hitter_features = [
        'G', 'PA', 'AB', 'R', 'H', '2B', '3B', 'HR', 'RBI', 'SB', 'BB', 'SO', 'AVG',
        'OBP', 'SLG', 'OPS', 'OPS+',
        'hr_30_plus', 'rbi_100_plus', 'avg_300_plus', '30_30_club',
        'is_leader_HR', 'is_leader_RBI', 'is_leader_AVG', 'is_leader_WAR', 'is_leader_OPS',
        'triple_crown_contender'
    ]
    
    # Pitcher-specific features
    pitcher_features = [
        'W', 'L', 'ERA', 'G', 'GS', 'CG', 'SHO', 'SV', 'IP', 'H', 'R', 'ER', 
        'HR', 'BB', 'SO', 'WHIP', 'ERA+', 'FIP',
        'wins_20_plus', 'so_200_plus', 'era_below_2_50', 'workhorse',
        'is_leader_W', 'is_leader_ERA', 'is_leader_SO', 'is_leader_WAR', 'is_leader_WHIP'
    ]
    
    # Target variable
    target = 'top3_finish'
    
    return universal_features, hitter_features, pitcher_features, target


def process_all_data(data_dir='data/raw', output_dir='data/processed'):
    """
    Main processing pipeline.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load raw data
    data = load_raw_data(data_dir)
    
    # Prepare standings
    standings_clean = prepare_standings_data(data['standings'])
    
    # Process hitters
    logger.info("Processing hitters...")
    hitters = data['hitters'].copy()
    
    # Handle Year column - use Season if both exist
    if 'Season' in hitters.columns and 'Year' in hitters.columns:
        hitters = hitters.drop('Year', axis=1)
        hitters = hitters.rename(columns={'Season': 'Year'})
    elif 'Season' in hitters.columns:
        hitters = hitters.rename(columns={'Season': 'Year'})
    
    hitters = merge_with_team_data(hitters, standings_clean)
    hitters = merge_with_mvp_voting(hitters, data['mvp_voting'])
    hitters = create_derived_features_hitters(hitters)
    
    # Process pitchers
    logger.info("Processing pitchers...")
    pitchers = data['pitchers'].copy()
    
    # Handle Year column - use Season if both exist
    if 'Season' in pitchers.columns and 'Year' in pitchers.columns:
        pitchers = pitchers.drop('Year', axis=1)
        pitchers = pitchers.rename(columns={'Season': 'Year'})
    elif 'Season' in pitchers.columns:
        pitchers = pitchers.rename(columns={'Season': 'Year'})
    
    pitchers = merge_with_team_data(pitchers, standings_clean)
    pitchers = merge_with_mvp_voting(pitchers, data['mvp_voting'])
    pitchers = create_derived_features_pitchers(pitchers)
    
    # Combine into unified dataset
    logger.info("Creating unified dataset...")
    
    # Get common columns
    common_cols = set(hitters.columns) & set(pitchers.columns)
    
    # Combine
    unified_df = pd.concat([hitters, pitchers], ignore_index=True, sort=False)
    
    # Save processed data
    output_file = f"{output_dir}/mvp_dataset.csv"
    unified_df.to_csv(output_file, index=False)
    logger.info(f"Saved processed dataset to {output_file}")
    logger.info(f"Total records: {len(unified_df)}")
    logger.info(f"MVP winners: {unified_df['mvp_winner'].sum()}")
    logger.info(f"Top-3 finishers: {unified_df['top3_finish'].sum()}")
    
    # Save separate datasets for analysis
    hitters.to_csv(f"{output_dir}/hitters_processed.csv", index=False)
    pitchers.to_csv(f"{output_dir}/pitchers_processed.csv", index=False)
    
    return unified_df


if __name__ == "__main__":
    from utils import setup_logging, load_config
    
    setup_logging()
    config = load_config()
    
    process_all_data()

