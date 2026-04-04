"""
Dixon-Coles Model Implementation and Visualization

Creates an attack vs defense scatterplot for EPL teams based on 
estimated parameters from the Dixon-Coles Poisson model.
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from adjustText import adjust_text

def load_data():
    """Load match data from MatchHistory format."""
    df = pd.read_csv('data/epl_all_schedule.csv')
    
    # Parse dates
    df['date'] = pd.to_datetime(df['date'])
    
    # Get completed matches only
    df = df[df['FTHG'].notna() & df['FTAG'].notna()].copy()
    df['FTHG'] = df['FTHG'].astype(int)
    df['FTAG'] = df['FTAG'].astype(int)
    
    return df

def rho_correction(home_goals, away_goals, home_exp, away_exp, rho):
    """
    Dixon-Coles correction factor for low-scoring matches.
    Addresses the underestimation of draws.
    """
    if home_goals == 0 and away_goals == 0:
        return 1 - home_exp * away_exp * rho
    elif home_goals == 0 and away_goals == 1:
        return 1 + home_exp * rho
    elif home_goals == 1 and away_goals == 0:
        return 1 + away_exp * rho
    elif home_goals == 1 and away_goals == 1:
        return 1 - rho
    else:
        return 1.0

def dixon_coles_log_likelihood(params, home_teams, away_teams, home_goals, away_goals, team_to_idx):
    """
    Calculate the negative log-likelihood for the Dixon-Coles model.
    
    Parameters:
    - attack: offensive strength for each team
    - defense: defensive weakness for each team  
    - home_adv: home advantage parameter
    - rho: correlation correction parameter
    """
    n_teams = len(team_to_idx)
    
    # Extract parameters
    attack = params[:n_teams]
    defense = params[n_teams:2*n_teams]
    home_adv = params[2*n_teams]
    rho = params[2*n_teams + 1]
    
    log_likelihood = 0
    
    for i in range(len(home_teams)):
        home_idx = team_to_idx[home_teams[i]]
        away_idx = team_to_idx[away_teams[i]]
        
        # Expected goals
        home_exp = np.exp(attack[home_idx] + defense[away_idx] + home_adv)
        away_exp = np.exp(attack[away_idx] + defense[home_idx])
        
        # Poisson probabilities
        home_prob = poisson.pmf(home_goals[i], home_exp)
        away_prob = poisson.pmf(away_goals[i], away_exp)
        
        # Dixon-Coles correction
        correction = rho_correction(home_goals[i], away_goals[i], home_exp, away_exp, rho)
        
        # Add to log likelihood
        if home_prob > 0 and away_prob > 0 and correction > 0:
            log_likelihood += np.log(home_prob * away_prob * correction)
    
    return -log_likelihood  # Negative because we minimize

def fit_dixon_coles(df, use_recent_only=True, n_recent_matches=None):
    """
    Fit the Dixon-Coles model to match data.
    
    Returns attack and defense parameters for each team.
    """
    if use_recent_only and n_recent_matches:
        df = df.nlargest(n_recent_matches, 'date')
    
    # Get unique teams
    teams = sorted(set(df['home_team'].unique()) | set(df['away_team'].unique()))
    team_to_idx = {team: i for i, team in enumerate(teams)}
    n_teams = len(teams)
    
    print(f"Fitting Dixon-Coles model to {len(df)} matches with {n_teams} teams...")
    
    # Prepare data
    home_teams = df['home_team'].values
    away_teams = df['away_team'].values
    home_goals = df['FTHG'].values
    away_goals = df['FTAG'].values
    
    # Initial parameters
    # attack, defense for each team, plus home_adv and rho
    initial_params = np.zeros(2 * n_teams + 2)
    initial_params[2 * n_teams] = 0.25  # home advantage
    initial_params[2 * n_teams + 1] = -0.1  # rho
    
    # Constraints: sum of attack = 0 (identifiability)
    def attack_sum_constraint(params):
        return np.sum(params[:n_teams])
    
    constraints = [{'type': 'eq', 'fun': attack_sum_constraint}]
    
    # Bounds for rho
    bounds = [(None, None)] * (2 * n_teams) + [(None, None), (-1, 1)]
    
    # Optimize
    result = minimize(
        dixon_coles_log_likelihood,
        initial_params,
        args=(home_teams, away_teams, home_goals, away_goals, team_to_idx),
        method='SLSQP',
        constraints=constraints,
        bounds=bounds,
        options={'maxiter': 1000, 'disp': False}
    )
    
    if result.success:
        print("Optimization converged successfully!")
    else:
        print(f"Warning: Optimization may not have converged. Message: {result.message}")
    
    # Extract parameters
    attack = result.x[:n_teams]
    defense = result.x[n_teams:2*n_teams]
    home_adv = result.x[2*n_teams]
    rho = result.x[2*n_teams + 1]
    
    print(f"Home advantage: {home_adv:.4f}")
    print(f"Rho (correlation): {rho:.4f}")
    
    # Create DataFrame with team parameters
    team_params = pd.DataFrame({
        'team': teams,
        'attack': attack,
        'defense': defense
    })
    
    return team_params, home_adv, rho

def get_team_colors():
    """Return EPL team colors for visualization."""
    colors = {
        'Arsenal': '#EF0107',
        'Aston Villa': '#670E36',
        'Bournemouth': '#DA291C',
        'Brentford': '#FFD700',
        'Brighton': '#0057B8',
        'Burnley': '#6C1D45',
        'Chelsea': '#034694',
        'Crystal Palace': '#1B458F',
        'Everton': '#003399',
        'Fulham': '#FFFFFF',
        'Ipswich': '#0000FF',
        'Leeds': '#FFCD00',
        'Leicester': '#003090',
        'Liverpool': '#C8102E',
        'Man City': '#6CABDD',
        'Man United': '#DA291C',
        'Newcastle': '#241F20',
        "Nott'm Forest": '#DD0000',
        'Sheffield United': '#EE2737',
        'Southampton': '#D71920',
        'Tottenham': '#132257',
        'Watford': '#FBEE23',
        'West Ham': '#7A263A',
        'Wolves': '#FDB913'
    }
    return colors

def create_dixon_coles_plot(team_params, save_path='data/dixon_coles_attack_defense.png'):
    """
    Create a scatter plot of attack vs defense parameters following academic standards.
    
    Features:
    - adjustText for automatic label placement without overlaps
    - Leader lines connecting labels to data points
    - Clean quadrant annotations outside data range
    - Proper axis labels with scale explanation
    - Data source citation
    """
    # Set up figure with academic styling
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 11))
    
    colors = get_team_colors()
    
    # Prepare data for plotting
    attacks = []
    defenses = []
    team_names = []
    point_colors = []
    edge_colors = []
    
    for _, row in team_params.iterrows():
        team = row['team']
        attack = row['attack']
        # NEGATE defense so higher = better (fewer goals conceded)
        defense = -row['defense']
        
        attacks.append(attack)
        defenses.append(defense)
        team_names.append(team)
        
        color = colors.get(team, '#888888')
        point_colors.append(color)
        edge_color = 'black' if color in ['#FFFFFF', '#FFCD00', '#FDB913', '#FBEE23', '#FFD700'] else 'white'
        edge_colors.append(edge_color)
    
    # Plot all points
    for i in range(len(attacks)):
        ax.scatter(attacks[i], defenses[i], s=250, c=point_colors[i], 
                   edgecolors=edge_colors[i], linewidths=2, zorder=5)
    
    # Create text labels for adjustText
    texts = []
    for i, team in enumerate(team_names):
        color = point_colors[i]
        text_color = 'black'  # Use black text for readability
        
        txt = ax.text(attacks[i], defenses[i], team, fontsize=12, fontweight='bold',
                      ha='center', va='center', color=text_color,
                      bbox=dict(boxstyle='round,pad=0.3', facecolor=color, 
                               alpha=0.9, edgecolor='gray', linewidth=0.8))
        texts.append(txt)
    
    # Use adjustText to prevent overlaps and add leader lines
    adjust_text(texts, x=attacks, y=defenses, ax=ax,
                arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.7),
                expand_points=(1.5, 1.5),
                force_points=(0.5, 0.5),
                force_text=(0.8, 0.8),
                only_move={'points': 'xy', 'text': 'xy'})
    
    # Add reference lines at 0 (league average)
    ax.axhline(y=0, color='#CC0000', linestyle='--', linewidth=1.2, alpha=0.6, zorder=1)
    ax.axvline(x=0, color='#CC0000', linestyle='--', linewidth=1.2, alpha=0.6, zorder=1)
    
    # Set axis limits with padding for annotations
    x_margin = (max(attacks) - min(attacks)) * 0.15
    y_margin = (max(defenses) - min(defenses)) * 0.15
    ax.set_xlim(min(attacks) - x_margin, max(attacks) + x_margin)
    ax.set_ylim(min(defenses) - y_margin, max(defenses) + y_margin)
    
    # Axis labels with scale explanation
    ax.set_xlabel('Attack Strength\n(log-scale: higher = more goals scored)', 
                  fontsize=14, fontweight='bold', labelpad=12)
    ax.set_ylabel('Defensive Strength\n(log-scale: higher = fewer goals conceded)', 
                  fontsize=14, fontweight='bold', labelpad=12)
    
    # Title
    ax.set_title('Dixon-Coles Model: EPL Team Attack vs Defense Parameters\n(2025-26 Season)', 
                 fontsize=16, fontweight='bold', pad=18)
    
    # Add quadrant annotations in corners (outside data)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # Position annotations at edges
    ax.annotate('Strong Attack\nStrong Defense', xy=(xlim[1], ylim[1]), 
                xytext=(-5, -5), textcoords='offset points',
                fontsize=11, ha='right', va='top', style='italic', color='#006600', alpha=0.8)
    ax.annotate('Weak Attack\nStrong Defense', xy=(xlim[0], ylim[1]), 
                xytext=(5, -5), textcoords='offset points',
                fontsize=11, ha='left', va='top', style='italic', color='#666666', alpha=0.8)
    ax.annotate('Strong Attack\nWeak Defense', xy=(xlim[1], ylim[0]), 
                xytext=(-5, 5), textcoords='offset points',
                fontsize=11, ha='right', va='bottom', style='italic', color='#666666', alpha=0.8)
    ax.annotate('Weak Attack\nWeak Defense', xy=(xlim[0], ylim[0]), 
                xytext=(5, 5), textcoords='offset points',
                fontsize=11, ha='left', va='bottom', style='italic', color='#CC0000', alpha=0.8)
    
    # Add subtitle with data info (as figure text, not overlapping data)
    n_matches = len(team_params)  # Will be passed or we use a global
    fig.text(0.5, 0.01, 
             'Data: English Premier League 2025-26 Season | Source: football-data.co.uk',
             ha='center', fontsize=11, style='italic', color='gray')
    
    # Configure grid
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)
    
    # Set spine visibility
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color('gray')
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.08)  # Make room for data source
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\nPlot saved to '{save_path}'")
    
    plt.show()
    
    return fig

def main():
    print("=" * 70)
    print("DIXON-COLES MODEL: ATTACK VS DEFENSE VISUALIZATION")
    print("=" * 70)
    
    # Load data
    print("\n1. LOADING DATA")
    print("-" * 40)
    df = load_data()
    
    # Filter for 2025-26 season only (season stored as integer 2526)
    df = df[df['season'] == 2526].copy()
    print(f"Loaded {len(df)} matches (2025-26 season only)")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    
    # Get current season teams
    current_teams = set(df['home_team'].unique()) | set(df['away_team'].unique())
    print(f"Teams in 2025-26 season: {len(current_teams)}")
    
    # Fit Dixon-Coles model
    print("\n2. FITTING DIXON-COLES MODEL")
    print("-" * 40)
    team_params, home_adv, rho = fit_dixon_coles(df)
    
    # Display team parameters sorted by attack strength
    print("\n3. TEAM PARAMETERS")
    print("-" * 40)
    print("\nSorted by Attack Strength:")
    attack_sorted = team_params.sort_values('attack', ascending=False)
    print(attack_sorted.to_string(index=False))
    
    print("\nSorted by Defense Strength:")
    defense_sorted = team_params.sort_values('defense', ascending=False)
    print(defense_sorted[['team', 'defense']].to_string(index=False))
    
    # Calculate overall team strength (attack + defense)
    team_params['overall'] = team_params['attack'] + team_params['defense']
    print("\nSorted by Overall Strength (Attack + Defense):")
    overall_sorted = team_params.sort_values('overall', ascending=False)
    print(overall_sorted[['team', 'attack', 'defense', 'overall']].to_string(index=False))
    
    # Create visualization
    print("\n4. CREATING VISUALIZATION")
    print("-" * 40)
    create_dixon_coles_plot(team_params)
    
    # Save parameters
    team_params.to_csv('data/dixon_coles_parameters.csv', index=False)
    print("\nParameters saved to 'data/dixon_coles_parameters.csv'")
    
    return team_params

if __name__ == "__main__":
    team_params = main()
