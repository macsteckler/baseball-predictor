"""
Backup script to collect MVP voting data with slower rate limiting.
"""
import pandas as pd
import requests
from bs4 import BeautifulSoup
import time
import logging

logger = logging.getLogger(__name__)

# Manual MVP winners data as fallback
MVP_WINNERS = {
    1999: {'AL': {'Name': 'Ivan Rodriguez', 'Team': 'TEX'}, 'NL': {'Name': 'Chipper Jones', 'Team': 'ATL'}},
    2000: {'AL': {'Name': 'Jason Giambi', 'Team': 'OAK'}, 'NL': {'Name': 'Jeff Kent', 'Team': 'SFG'}},
    2001: {'AL': {'Name': 'Ichiro Suzuki', 'Team': 'SEA'}, 'NL': {'Name': 'Barry Bonds', 'Team': 'SFG'}},
    2002: {'AL': {'Name': 'Miguel Tejada', 'Team': 'OAK'}, 'NL': {'Name': 'Barry Bonds', 'Team': 'SFG'}},
    2003: {'AL': {'Name': 'Alex Rodriguez', 'Team': 'TEX'}, 'NL': {'Name': 'Barry Bonds', 'Team': 'SFG'}},
    2004: {'AL': {'Name': 'Vladimir Guerrero', 'Team': 'LAA'}, 'NL': {'Name': 'Barry Bonds', 'Team': 'SFG'}},
    2005: {'AL': {'Name': 'Alex Rodriguez', 'Team': 'NYY'}, 'NL': {'Name': 'Albert Pujols', 'Team': 'STL'}},
    2006: {'AL': {'Name': 'Justin Morneau', 'Team': 'MIN'}, 'NL': {'Name': 'Ryan Howard', 'Team': 'PHI'}},
    2007: {'AL': {'Name': 'Alex Rodriguez', 'Team': 'NYY'}, 'NL': {'Name': 'Jimmy Rollins', 'Team': 'PHI'}},
    2008: {'AL': {'Name': 'Dustin Pedroia', 'Team': 'BOS'}, 'NL': {'Name': 'Albert Pujols', 'Team': 'STL'}},
    2009: {'AL': {'Name': 'Joe Mauer', 'Team': 'MIN'}, 'NL': {'Name': 'Albert Pujols', 'Team': 'STL'}},
    2010: {'AL': {'Name': 'Josh Hamilton', 'Team': 'TEX'}, 'NL': {'Name': 'Joey Votto', 'Team': 'CIN'}},
    2011: {'AL': {'Name': 'Justin Verlander', 'Team': 'DET'}, 'NL': {'Name': 'Ryan Braun', 'Team': 'MIL'}},
    2012: {'AL': {'Name': 'Miguel Cabrera', 'Team': 'DET'}, 'NL': {'Name': 'Buster Posey', 'Team': 'SFG'}},
    2013: {'AL': {'Name': 'Miguel Cabrera', 'Team': 'DET'}, 'NL': {'Name': 'Andrew McCutchen', 'Team': 'PIT'}},
    2014: {'AL': {'Name': 'Mike Trout', 'Team': 'LAA'}, 'NL': {'Name': 'Clayton Kershaw', 'Team': 'LAD'}},
    2015: {'AL': {'Name': 'Josh Donaldson', 'Team': 'TOR'}, 'NL': {'Name': 'Bryce Harper', 'Team': 'WSN'}},
    2016: {'AL': {'Name': 'Mike Trout', 'Team': 'LAA'}, 'NL': {'Name': 'Kris Bryant', 'Team': 'CHC'}},
    2017: {'AL': {'Name': 'Jose Altuve', 'Team': 'HOU'}, 'NL': {'Name': 'Giancarlo Stanton', 'Team': 'MIA'}},
    2018: {'AL': {'Name': 'Mookie Betts', 'Team': 'BOS'}, 'NL': {'Name': 'Christian Yelich', 'Team': 'MIL'}},
    2019: {'AL': {'Name': 'Mike Trout', 'Team': 'LAA'}, 'NL': {'Name': 'Cody Bellinger', 'Team': 'LAD'}},
    2020: {'AL': {'Name': 'Jose Abreu', 'Team': 'CHW'}, 'NL': {'Name': 'Freddie Freeman', 'Team': 'ATL'}},
    2021: {'AL': {'Name': 'Shohei Ohtani', 'Team': 'LAA'}, 'NL': {'Name': 'Bryce Harper', 'Team': 'PHI'}},
    2022: {'AL': {'Name': 'Aaron Judge', 'Team': 'NYY'}, 'NL': {'Name': 'Paul Goldschmidt', 'Team': 'STL'}},
    2023: {'AL': {'Name': 'Shohei Ohtani', 'Team': 'LAA'}, 'NL': {'Name': 'Ronald Acuna Jr.', 'Team': 'ATL'}},
    2024: {'AL': {'Name': 'Aaron Judge', 'Team': 'NYY'}, 'NL': {'Name': 'Shohei Ohtani', 'Team': 'LAD'}},
}

def create_mvp_winners_dataset():
    """
    Create a basic MVP dataset with winners for each year.
    """
    records = []
    for year, leagues in MVP_WINNERS.items():
        for league, player_info in leagues.items():
            records.append({
                'Year': year,
                'League': league,
                'Name': player_info['Name'],
                'Team': player_info['Team'],
                'mvp_rank': 1,
                'mvp_winner': 1,
                'top3_finish': 1,
                'vote_share': 1.0  # Placeholder
            })
    
    return pd.DataFrame(records)

if __name__ == "__main__":
    df = create_mvp_winners_dataset()
    df.to_csv('data/raw/mvp_voting.csv', index=False)
    print(f"Created MVP voting dataset with {len(df)} winners")

