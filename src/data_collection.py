"""
Data collection module for MLB MVP prediction model.
Uses pybaseball library to collect player statistics and MVP voting data.
"""
import logging
import pandas as pd
import numpy as np
from pybaseball import batting_stats, pitching_stats, standings
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
import time


logger = logging.getLogger(__name__)


def collect_hitter_stats(start_year, end_year, min_pa=502):
    """
    Collect batting statistics for all qualified hitters.
    
    Parameters:
    -----------
    start_year : int
        Starting year for data collection
    end_year : int
        Ending year for data collection
    min_pa : int
        Minimum plate appearances to qualify
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with all hitter statistics
    """
    logger.info(f"Collecting hitter stats from {start_year} to {end_year}")
    
    all_hitter_data = []
    
    for year in tqdm(range(start_year, end_year + 1), desc="Collecting hitter stats"):
        try:
            # Get batting stats for the year
            df = batting_stats(year)
            
            if df is not None and not df.empty:
                # Add year column
                df['Year'] = year
                
                # Filter by minimum plate appearances
                df = df[df['PA'] >= min_pa].copy()
                
                # Add player type
                df['player_type'] = 'Hitter'
                
                all_hitter_data.append(df)
                logger.info(f"Collected {len(df)} qualified hitters for {year}")
            
            time.sleep(1)  # Be nice to the API
            
        except Exception as e:
            logger.error(f"Error collecting hitter stats for {year}: {e}")
            continue
    
    if all_hitter_data:
        result = pd.concat(all_hitter_data, ignore_index=True)
        logger.info(f"Total hitters collected: {len(result)}")
        return result
    else:
        logger.warning("No hitter data collected")
        return pd.DataFrame()


def collect_pitcher_stats(start_year, end_year, min_ip=162):
    """
    Collect pitching statistics for all qualified pitchers.
    
    Parameters:
    -----------
    start_year : int
        Starting year for data collection
    end_year : int
        Ending year for data collection
    min_ip : int
        Minimum innings pitched to qualify
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with all pitcher statistics
    """
    logger.info(f"Collecting pitcher stats from {start_year} to {end_year}")
    
    all_pitcher_data = []
    
    for year in tqdm(range(start_year, end_year + 1), desc="Collecting pitcher stats"):
        try:
            # Get pitching stats for the year
            df = pitching_stats(year)
            
            if df is not None and not df.empty:
                # Add year column
                df['Year'] = year
                
                # Filter by minimum innings pitched
                df = df[df['IP'] >= min_ip].copy()
                
                # Add player type
                df['player_type'] = 'Pitcher'
                
                all_pitcher_data.append(df)
                logger.info(f"Collected {len(df)} qualified pitchers for {year}")
            
            time.sleep(1)  # Be nice to the API
            
        except Exception as e:
            logger.error(f"Error collecting pitcher stats for {year}: {e}")
            continue
    
    if all_pitcher_data:
        result = pd.concat(all_pitcher_data, ignore_index=True)
        logger.info(f"Total pitchers collected: {len(result)}")
        return result
    else:
        logger.warning("No pitcher data collected")
        return pd.DataFrame()


def collect_team_standings(start_year, end_year):
    """
    Collect team standings for each year.
    
    Parameters:
    -----------
    start_year : int
        Starting year
    end_year : int
        Ending year
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with team standings
    """
    logger.info(f"Collecting team standings from {start_year} to {end_year}")
    
    all_standings = []
    
    for year in tqdm(range(start_year, end_year + 1), desc="Collecting standings"):
        try:
            # Get standings for both leagues
            standings_data = standings(year)
            
            if standings_data:
                for league_data in standings_data:
                    if league_data is not None and not league_data.empty:
                        league_data['Year'] = year
                        all_standings.append(league_data)
            
            time.sleep(1)  # Be nice to the API
            
        except Exception as e:
            logger.error(f"Error collecting standings for {year}: {e}")
            continue
    
    if all_standings:
        result = pd.concat(all_standings, ignore_index=True)
        logger.info(f"Total team-years collected: {len(result)}")
        return result
    else:
        logger.warning("No standings data collected")
        return pd.DataFrame()


def scrape_mvp_voting_year(year, league):
    """
    Scrape MVP voting results for a specific year and league from Baseball-Reference.
    
    Parameters:
    -----------
    year : int
        Year to scrape
    league : str
        League ('AL' or 'NL')
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with MVP voting results
    """
    league_code = 'AL' if league == 'AL' else 'NL'
    url = f"https://www.baseball-reference.com/awards/awards_{year}.shtml"
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'lxml')
        
        # Find the MVP voting table for the specific league
        table_id = f"mvp_{league_code}_voting"
        table = soup.find('table', {'id': table_id})
        
        if table is None:
            logger.warning(f"MVP voting table not found for {year} {league}")
            return pd.DataFrame()
        
        # Parse table
        rows = []
        for tr in table.find('tbody').find_all('tr'):
            if tr.get('class') and 'divider' in tr.get('class'):
                continue
                
            row_data = {}
            
            # Get rank
            rank_td = tr.find('th', {'data-stat': 'rank'})
            if rank_td:
                rank_text = rank_td.get_text(strip=True)
                try:
                    row_data['mvp_rank'] = int(rank_text)
                except:
                    continue
            
            # Get player name
            name_td = tr.find('td', {'data-stat': 'player'})
            if name_td:
                row_data['Name'] = name_td.get_text(strip=True)
            
            # Get vote share
            share_td = tr.find('td', {'data-stat': 'vote_points_max'})
            if share_td:
                try:
                    row_data['vote_share'] = float(share_td.get_text(strip=True))
                except:
                    row_data['vote_share'] = 0.0
            
            # Get team
            team_td = tr.find('td', {'data-stat': 'team_name_id'})
            if team_td:
                row_data['Team'] = team_td.get_text(strip=True)
            
            if row_data:
                row_data['Year'] = year
                row_data['League'] = league
                rows.append(row_data)
        
        if rows:
            df = pd.DataFrame(rows)
            # Create binary winner flag
            df['mvp_winner'] = (df['mvp_rank'] == 1).astype(int)
            # Create top-3 flag
            df['top3_finish'] = (df['mvp_rank'] <= 3).astype(int)
            return df
        
    except Exception as e:
        logger.error(f"Error scraping MVP voting for {year} {league}: {e}")
    
    return pd.DataFrame()


def collect_mvp_voting(start_year, end_year):
    """
    Collect MVP voting results for all years and both leagues.
    
    Parameters:
    -----------
    start_year : int
        Starting year
    end_year : int
        Ending year
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with MVP voting results
    """
    logger.info(f"Collecting MVP voting from {start_year} to {end_year}")
    
    all_mvp_data = []
    
    for year in tqdm(range(start_year, end_year + 1), desc="Collecting MVP voting"):
        for league in ['AL', 'NL']:
            df = scrape_mvp_voting_year(year, league)
            if not df.empty:
                all_mvp_data.append(df)
                logger.info(f"Collected MVP voting for {year} {league}: {len(df)} players")
            
            time.sleep(2)  # Be respectful to Baseball-Reference
    
    if all_mvp_data:
        result = pd.concat(all_mvp_data, ignore_index=True)
        logger.info(f"Total MVP voting records: {len(result)}")
        return result
    else:
        logger.warning("No MVP voting data collected")
        return pd.DataFrame()


def collect_all_data(start_year, end_year, output_dir='data/raw'):
    """
    Collect all data needed for MVP prediction model.
    
    Parameters:
    -----------
    start_year : int
        Starting year
    end_year : int
        Ending year
    output_dir : str
        Directory to save raw data
        
    Returns:
    --------
    dict
        Dictionary with all collected DataFrames
    """
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Starting data collection from {start_year} to {end_year}")
    
    # Collect hitter stats
    hitters = collect_hitter_stats(start_year, end_year)
    if not hitters.empty:
        hitters.to_csv(f"{output_dir}/hitters.csv", index=False)
        logger.info(f"Saved hitter stats to {output_dir}/hitters.csv")
    
    # Collect pitcher stats
    pitchers = collect_pitcher_stats(start_year, end_year)
    if not pitchers.empty:
        pitchers.to_csv(f"{output_dir}/pitchers.csv", index=False)
        logger.info(f"Saved pitcher stats to {output_dir}/pitchers.csv")
    
    # Collect team standings
    team_standings = collect_team_standings(start_year, end_year)
    if not team_standings.empty:
        team_standings.to_csv(f"{output_dir}/standings.csv", index=False)
        logger.info(f"Saved standings to {output_dir}/standings.csv")
    
    # Collect MVP voting
    mvp_voting = collect_mvp_voting(start_year, end_year)
    if not mvp_voting.empty:
        mvp_voting.to_csv(f"{output_dir}/mvp_voting.csv", index=False)
        logger.info(f"Saved MVP voting to {output_dir}/mvp_voting.csv")
    
    logger.info("Data collection complete!")
    
    return {
        'hitters': hitters,
        'pitchers': pitchers,
        'standings': team_standings,
        'mvp_voting': mvp_voting
    }


if __name__ == "__main__":
    from utils import setup_logging, load_config
    
    setup_logging()
    config = load_config()
    
    start_year = config['data_collection']['start_year']
    end_year = config['data_collection']['end_year']
    
    collect_all_data(start_year, end_year)

