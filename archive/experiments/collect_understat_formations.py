"""
Collect formation data from Understat for all EPL matches.
Uses understat package to get player positions and infers formations.
"""
import asyncio
import aiohttp
import pandas as pd
from understat import Understat


def infer_formation(players_dict):
    """Infer formation from player position data.
    
    Understat positions:
      GK                          - Goalkeeper
      DC, DL, DR, DWL, DWR        - Defenders
      DMC, DML, DMR               - Defensive midfielders
      MC, ML, MR                  - Central midfielders
      AMC, AML, AMR               - Attacking midfielders
      FW, FWL, FWR                - Forwards
      Sub                         - Substitute (not starter)
    """
    plist = list(players_dict.values()) if isinstance(players_dict, dict) else players_dict
    starters = [p for p in plist if p.get('position', '') not in ('Sub', '')]
    
    defenders = 0
    def_mids = 0
    central_mids = 0
    att_mids = 0
    forwards = 0
    
    for p in starters:
        pos = p['position']
        if pos == 'GK':
            continue
        elif pos in ('DC', 'DL', 'DR', 'DWL', 'DWR'):
            defenders += 1
        elif pos in ('DMC', 'DML', 'DMR'):
            def_mids += 1
        elif pos in ('MC', 'ML', 'MR'):
            central_mids += 1
        elif pos in ('AMC', 'AML', 'AMR'):
            att_mids += 1
        elif pos in ('FW', 'FWL', 'FWR'):
            forwards += 1
    
    # Build formation with non-zero layers
    parts = []
    if defenders > 0:
        parts.append(str(defenders))
    if def_mids > 0:
        parts.append(str(def_mids))
    if central_mids > 0:
        parts.append(str(central_mids))
    if att_mids > 0:
        parts.append(str(att_mids))
    if forwards > 0:
        parts.append(str(forwards))
    
    total_outfield = defenders + def_mids + central_mids + att_mids + forwards
    if total_outfield != 10:
        # Fallback: simple D-M-F
        mids = def_mids + central_mids + att_mids
        return f"{defenders}-{mids}-{forwards}"
    
    return '-'.join(parts)


async def collect_all_formations(seasons):
    """Collect formation data for all EPL matches across given seasons."""
    session = aiohttp.ClientSession()
    understat = Understat(session)
    
    all_data = []
    
    for season in seasons:
        print(f"\n=== Season {season}/{season+1} ===")
        fixtures = await understat.get_league_results('epl', season)
        finished = [f for f in fixtures if f.get('isResult', False)]
        print(f"Found {len(finished)} finished matches")
        
        for i, fixture in enumerate(finished):
            match_id = fixture['id']
            date = fixture['datetime'][:10]
            home = fixture['h']['title']
            away = fixture['a']['title']
            h_goals = fixture['goals']['h']
            a_goals = fixture['goals']['a']
            h_xg = fixture['xG']['h']
            a_xg = fixture['xG']['a']
            
            try:
                players = await understat.get_match_players(match_id)
                h_formation = infer_formation(players['h'])
                a_formation = infer_formation(players['a'])
            except Exception as e:
                print(f"  Error for match {match_id}: {e}")
                h_formation = ""
                a_formation = ""
            
            all_data.append({
                'date': date,
                'home_team': home,
                'away_team': away,
                'home_goals': h_goals,
                'away_goals': a_goals,
                'home_xg': h_xg,
                'away_xg': a_xg,
                'home_formation': h_formation,
                'away_formation': a_formation,
                'source': 'understat',
                'match_id': match_id,
                'season': f"{str(season)[-2:]}{str(season+1)[-2:]}",
            })
            
            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(finished)} matches")
            
            # Small delay to be respectful
            await asyncio.sleep(0.2)
        
        print(f"  Completed season {season}: {len(finished)} matches")
    
    await session.close()
    return all_data


async def main():
    # Collect 2022/23, 2023/24, and 2024/25 seasons
    seasons = [2022, 2023, 2024]
    data = await collect_all_formations(seasons)
    
    df = pd.DataFrame(data)
    
    # Map team names to FBref style
    NAME_MAP = {
        "Manchester United": "Manchester Utd",
        "Newcastle United": "Newcastle Utd",
        "Nottingham Forest": "Nott'ham Forest",
        "Wolverhampton Wanderers": "Wolves",
        "Sheffield United": "Sheffield Utd",
        "Brighton and Hove Albion": "Brighton",
        "West Ham United": "West Ham",
        "Leeds United": "Leeds United",
        "Luton Town": "Luton Town",
        "Leicester City": "Leicester City",
        "Tottenham": "Tottenham",
    }
    df['home_team'] = df['home_team'].map(lambda x: NAME_MAP.get(x, x))
    df['away_team'] = df['away_team'].map(lambda x: NAME_MAP.get(x, x))
    
    output_path = 'data/understat_formations.csv'
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} records to {output_path}")
    
    # Show formation distribution
    all_f = df['home_formation'].tolist() + df['away_formation'].tolist()
    all_f = [f for f in all_f if f]
    print(f"\nFormation distribution ({len(all_f)} total):")
    print(pd.Series(all_f).value_counts().head(20).to_string())
    
    # Per-season summary
    for season in df['season'].unique():
        sdf = df[df['season'] == season]
        has_f = sdf['home_formation'].notna() & (sdf['home_formation'] != '')
        print(f"\nSeason {season}: {has_f.sum()}/{len(sdf)} matches with formations")


if __name__ == '__main__':
    asyncio.run(main())
