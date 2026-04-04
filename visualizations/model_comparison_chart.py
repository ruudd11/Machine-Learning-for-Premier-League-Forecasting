"""
Model Accuracy Comparison Bar Chart

Creates a professional bar chart comparing prediction accuracy 
across all implemented models for the poster.
"""

import matplotlib.pyplot as plt
import numpy as np

# Model results from project implementation
models = [
    'Random\nBaseline',
    'Stratified\nBaseline', 
    'Always\nHome Win',
    'Logistic\nRegression',
    'Elo\nRatings',
    'Poisson',
    'Random\nForest',
    'XGBoost'
]

accuracies = [
    33.00,   # Random baseline
    37.50,   # Stratified baseline
    44.49,   # Always home win
    48.90,   # Logistic Regression
    50.37,   # Elo ratings
    50.74,   # Poisson
    48.53,   # Random Forest
    45.96    # XGBoost
]

# Create figure
fig, ax = plt.subplots(figsize=(12, 7))

# Color coding: baselines (grey), statistical (blue), ML (green)
colors = ['#9E9E9E', '#9E9E9E', '#9E9E9E',  # Baselines (grey)
          '#2196F3', '#2196F3', '#2196F3',   # Statistical (blue)
          '#4CAF50', '#4CAF50']               # ML (green)

# Create bars
bars = ax.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.2)

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax.annotate(f'{acc:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=11, fontweight='bold')

# Add horizontal line for random baseline
ax.axhline(y=33.33, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Random chance (33.3%)')

# Customize axes
ax.set_ylabel('Prediction Accuracy (%)', fontsize=13, fontweight='bold')
ax.set_xlabel('Model', fontsize=13, fontweight='bold')
ax.set_title('EPL Match Outcome Prediction: Model Comparison\n(2022-2026 Dataset, Three-Way Classification)', 
             fontsize=14, fontweight='bold', pad=15)

# Set y-axis limits
ax.set_ylim(0, 60)
ax.set_yticks(np.arange(0, 65, 10))

# Add grid
ax.yaxis.grid(True, linestyle='--', alpha=0.3)
ax.set_axisbelow(True)

# Create legend for color coding
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#9E9E9E', edgecolor='black', label='Baselines'),
    Patch(facecolor='#2196F3', edgecolor='black', label='Statistical Models'),
    Patch(facecolor='#4CAF50', edgecolor='black', label='Machine Learning'),
    plt.Line2D([0], [0], color='red', linestyle='--', label='Random chance')
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

# Rotate x-axis labels slightly for readability
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)

# Add annotation for best model
best_idx = np.argmax(accuracies)
ax.annotate('Best: 50.7%', 
            xy=(best_idx, accuracies[best_idx]),
            xytext=(best_idx + 0.5, accuracies[best_idx] + 5),
            fontsize=10, fontweight='bold', color='#1565C0',
            arrowprops=dict(arrowstyle='->', color='#1565C0', lw=1.5))

plt.tight_layout()

# Save figure
plt.savefig('data/model_comparison_chart.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("Chart saved to 'data/model_comparison_chart.png'")

plt.show()
