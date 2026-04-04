"""
Bar chart: Formation xG relative to team average (EPL 2024/25).

Normalises by team quality to avoid selection bias — e.g. weaker teams
playing 5-at-the-back against top sides would otherwise inflate xG-against
for those formations.  Instead, we show how much better/worse a formation
performs compared to the TEAM'S OWN season average.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --- Load full season data (including matches without formation info) ---
df_full = pd.read_csv("data/epl_2024_schedule_with_formations.csv")

# Build long-form: one row per team-match (all matches, for team averages)
home_all = df_full[["home_team", "home_xg", "away_xg"]].rename(
    columns={"home_team": "team", "home_xg": "xg_for", "away_xg": "xg_against"}
)
away_all = df_full[["away_team", "away_xg", "home_xg"]].rename(
    columns={"away_team": "team", "away_xg": "xg_for", "home_xg": "xg_against"}
)
all_matches = pd.concat([home_all, away_all], ignore_index=True)

# Compute each team's season-average xG for and against
team_avg = all_matches.groupby("team").agg(
    team_avg_xg_for=("xg_for", "mean"),
    team_avg_xg_against=("xg_against", "mean"),
).reset_index()

# --- Now build long-form for matches WITH formation data ---
df = df_full[df_full["home_formation"].notna() & df_full["away_formation"].notna()]

home = df[["home_team", "home_formation", "home_xg", "away_xg"]].rename(
    columns={"home_team": "team", "home_formation": "formation",
             "home_xg": "xg_for", "away_xg": "xg_against"}
)
away = df[["away_team", "away_formation", "away_xg", "home_xg"]].rename(
    columns={"away_team": "team", "away_formation": "formation",
             "away_xg": "xg_for", "home_xg": "xg_against"}
)
long = pd.concat([home, away], ignore_index=True)

# Merge in team averages and compute relative xG
long = long.merge(team_avg, on="team", how="left")
long["rel_xg_for"] = long["xg_for"] - long["team_avg_xg_for"]
long["rel_xg_against"] = long["xg_against"] - long["team_avg_xg_against"]

# Group by formation
stats = long.groupby("formation").agg(
    avg_rel_xg_for=("rel_xg_for", "mean"),
    avg_rel_xg_against=("rel_xg_against", "mean"),
    avg_xg_for=("xg_for", "mean"),
    avg_xg_against=("xg_against", "mean"),
    count=("xg_for", "size"),
).reset_index()

# Only show formations used at least 3 times
stats = stats[stats["count"] >= 3].sort_values("avg_rel_xg_for", ascending=False)

# ---- Plot ----
fig, axes = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 1]})

# --- Top chart: team-quality adjusted (relative to team average) ---
ax = axes[0]
x = np.arange(len(stats))
width = 0.35

bars_for = ax.bar(x - width / 2, stats["avg_rel_xg_for"], width,
                  label="xG For vs Team Avg", color="#2196F3")
bars_against = ax.bar(x + width / 2, stats["avg_rel_xg_against"], width,
                      label="xG Against vs Team Avg", color="#F44336", alpha=0.8)

ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_xlabel("Formation", fontsize=12)
ax.set_ylabel("xG Difference from Team Average", fontsize=12)
ax.set_title("Formation xG Relative to Team Average (Adjusted for Team Quality)",
             fontsize=13, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(stats["formation"], rotation=45, ha="right", fontsize=10)
ax.legend(fontsize=10)
ax.grid(axis="y", alpha=0.3)

for i, (bar_f, count) in enumerate(zip(bars_for, stats["count"])):
    y_pos = max(bar_f.get_height(), 0) + 0.03
    ax.text(bar_f.get_x() + bar_f.get_width() / 2, y_pos,
            f"n={count}", ha="center", va="bottom", fontsize=8, color="gray")

# --- Bottom chart: raw averages for comparison ---
ax2 = axes[1]
bars_for2 = ax2.bar(x - width / 2, stats["avg_xg_for"], width,
                    label="Avg xG For (Raw)", color="#2196F3", alpha=0.5)
bars_against2 = ax2.bar(x + width / 2, stats["avg_xg_against"], width,
                        label="Avg xG Against (Raw)", color="#F44336", alpha=0.5)

ax2.set_xlabel("Formation", fontsize=12)
ax2.set_ylabel("Average xG", fontsize=12)
ax2.set_title("Raw Average xG by Formation (Not Adjusted — For Comparison)",
              fontsize=13, fontweight="bold")
ax2.set_xticks(x)
ax2.set_xticklabels(stats["formation"], rotation=45, ha="right", fontsize=10)
ax2.legend(fontsize=10)
ax2.grid(axis="y", alpha=0.3)

for i, (bar_f, count) in enumerate(zip(bars_for2, stats["count"])):
    ax2.text(bar_f.get_x() + bar_f.get_width() / 2,
             bar_f.get_height() + 0.03,
             f"n={count}", ha="center", va="bottom", fontsize=8, color="gray")

plt.tight_layout()
plt.savefig("data/formation_xg_chart.png", dpi=150, bbox_inches="tight")
plt.show()
print("Chart saved to data/formation_xg_chart.png")
