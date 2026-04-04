"""
Baseline Models for Football Match Prediction
==============================================

This module implements baseline models to establish performance benchmarks.
These baselines provide the floor against which ML models will be compared.

Baseline Models Implemented:
1. Random Predictions - Uniform random selection of outcomes
2. Class Distribution (Stratified) - Predictions matching historical outcome distribution
3. Always Home Win - Naive strategy assuming home advantage
4. Always Draw - Conservative strategy
"""

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# Baseline Model Classes
# =============================================================================

class RandomBaseline:
    """Random prediction baseline - uniform random selection."""
    
    def __init__(self, classes=['H', 'D', 'A'], random_state=42):
        self.classes = classes
        self.random_state = random_state
        
    def fit(self, y_train):
        """No fitting required for uniform random."""
        np.random.seed(self.random_state)
        return self
        
    def predict(self, n_samples):
        """Generate random predictions."""
        return np.random.choice(self.classes, size=n_samples)
    
    def predict_proba(self, n_samples):
        """Return uniform probabilities."""
        n_classes = len(self.classes)
        return np.full((n_samples, n_classes), 1/n_classes)


class StratifiedBaseline:
    """Predicts based on historical class distribution."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.class_probs = None
        self.classes = None
        
    def fit(self, y_train):
        """Learn class distribution from training data."""
        np.random.seed(self.random_state)
        value_counts = pd.Series(y_train).value_counts(normalize=True)
        self.classes = value_counts.index.tolist()
        self.class_probs = value_counts.values
        return self
        
    def predict(self, n_samples):
        """Generate predictions based on learned distribution."""
        return np.random.choice(self.classes, size=n_samples, p=self.class_probs)
    
    def predict_proba(self, n_samples):
        """Return class probabilities."""
        return np.tile(self.class_probs, (n_samples, 1))


class AlwaysHomeBaseline:
    """Always predicts home win."""
    
    def fit(self, y_train):
        return self
        
    def predict(self, n_samples):
        return np.full(n_samples, 'H')
    
    def predict_proba(self, n_samples):
        # H=1.0, D=0.0, A=0.0
        probs = np.zeros((n_samples, 3))
        probs[:, 2] = 1.0  # Index 2 = Home
        return probs


class AlwaysDrawBaseline:
    """Always predicts draw."""
    
    def fit(self, y_train):
        return self
        
    def predict(self, n_samples):
        return np.full(n_samples, 'D')


# =============================================================================
# Helper Functions
# =============================================================================

def extract_result(score):
    """Extract match result from score string.
    
    Args:
        score: Score string in format 'X–Y' or 'X-Y'
        
    Returns:
        'H' for home win, 'A' for away win, 'D' for draw, None if invalid
    """
    if pd.isna(score):
        return None
    try:
        # Handle both dash types
        score = str(score).replace('–', '-')
        home_goals, away_goals = map(int, score.split('-'))
        if home_goals > away_goals:
            return 'H'  # Home win
        elif home_goals < away_goals:
            return 'A'  # Away win
        else:
            return 'D'  # Draw
    except:
        return None


def load_and_prepare_data(data_dir='data', use_updated=True):
    """Load schedule data for all available seasons.
    
    Args:
        data_dir: Directory containing data files
        use_updated: If True, use new MatchHistory format (epl_all_schedule.csv)
                    If False, use old FBref format (epl_20XX_schedule.csv)
    """
    if use_updated:
        # Use updated MatchHistory data (more matches, includes betting odds)
        try:
            all_schedules = pd.read_csv(f'{data_dir}/epl_all_schedule.csv')
            
            # MatchHistory format: FTR for result (already H/D/A)
            all_schedules['result'] = all_schedules['FTR']
            
            # Ensure consistent team name format
            all_schedules['home_team'] = all_schedules['home_team'].str.strip()
            all_schedules['away_team'] = all_schedules['away_team'].str.strip()
            
            print(f"Loaded {len(all_schedules)} matches from MatchHistory data")
            
            # Group by season
            for season in all_schedules['season'].unique():
                count = len(all_schedules[all_schedules['season'] == season])
                print(f"  Season {season}: {count} matches")
            
            print(f"\nResult Distribution:")
            print(all_schedules['result'].value_counts())
            print(f"\nResult Percentages:")
            print(all_schedules['result'].value_counts(normalize=True).round(3) * 100)
            
            return all_schedules
        except FileNotFoundError:
            print("Updated data not found, falling back to FBref format...")
            use_updated = False
    
    if not use_updated:
        # Original FBref format
        schedule_2023 = pd.read_csv(f'{data_dir}/epl_2023_schedule.csv')
        schedule_2024 = pd.read_csv(f'{data_dir}/epl_2024_schedule.csv')
        schedule_2025 = pd.read_csv(f'{data_dir}/epl_2025_schedule.csv')
        
        # Combine all schedules
        all_schedules = pd.concat([schedule_2023, schedule_2024, schedule_2025], ignore_index=True)
        
        print(f"Total matches loaded: {len(all_schedules)}")
        print(f"\nSeasons breakdown:")
        print(f"  2023-24: {len(schedule_2023)} matches")
        print(f"  2024-25: {len(schedule_2024)} matches")
        print(f"  2025-26: {len(schedule_2025)} matches")
        
        # Extract results
        all_schedules['result'] = all_schedules['score'].apply(extract_result)
        
        # Filter to completed matches only
        completed_matches = all_schedules[all_schedules['result'].notna()].copy()
        
        print(f"\nCompleted matches: {len(completed_matches)}")
        print(f"\nResult Distribution:")
        print(completed_matches['result'].value_counts())
        print(f"\nResult Percentages:")
        print(completed_matches['result'].value_counts(normalize=True).round(3) * 100)
        
        return completed_matches


def create_temporal_split(completed_matches, test_ratio=0.2):
    """Create train/test split using temporal ordering."""
    # Convert date to datetime and sort
    completed_matches['date'] = pd.to_datetime(completed_matches['date'])
    completed_matches = completed_matches.sort_values('date').reset_index(drop=True)
    
    # Temporal split
    split_idx = int(len(completed_matches) * (1 - test_ratio))
    
    train_data = completed_matches.iloc[:split_idx].copy()
    test_data = completed_matches.iloc[split_idx:].copy()
    
    print(f"\nTraining set: {len(train_data)} matches")
    print(f"  Date range: {train_data['date'].min().date()} to {train_data['date'].max().date()}")
    print(f"\nTest set: {len(test_data)} matches")
    print(f"  Date range: {test_data['date'].min().date()} to {test_data['date'].max().date()}")
    
    return train_data, test_data


def run_baseline_multiple_times(baseline_class, y_train, y_test, n_runs=100, **kwargs):
    """Run a baseline model multiple times to get accuracy distribution."""
    accuracies = []
    for i in range(n_runs):
        baseline = baseline_class(random_state=i, **kwargs)
        baseline.fit(y_train)
        y_pred = baseline.predict(len(y_test))
        accuracies.append(accuracy_score(y_test, y_pred))
    return np.array(accuracies)


def evaluate_baseline(name, y_test, y_pred):
    """Evaluate a baseline model and print results."""
    accuracy = accuracy_score(y_test, y_pred)
    
    print("=" * 50)
    print(f"BASELINE: {name.upper()}")
    print("=" * 50)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Away', 'Draw', 'Home'], zero_division=0))
    
    return accuracy


def plot_baseline_comparison(baseline_results):
    """Create visualization of baseline comparison."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#DDA0DD']
    n_bars = len(baseline_results)
    bars = ax.barh(baseline_results['Model'], baseline_results['Accuracy %'], 
                   color=colors[:n_bars])
    
    # Add value labels
    for bar, acc in zip(bars, baseline_results['Accuracy %']):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{acc:.2f}%', va='center', fontsize=12, fontweight='bold')
    
    # Add reference lines
    ax.axvline(x=33.33, color='red', linestyle='--', alpha=0.7, label='Random chance (33.3%)')
    
    ax.set_xlabel('Accuracy (%)', fontsize=12)
    ax.set_title('Baseline Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 60)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig('data/baseline_comparison.png', dpi=150)
    print("\nPlot saved to 'data/baseline_comparison.png'")
    plt.show()


def plot_accuracy_distributions(random_accuracies, stratified_accuracies):
    """Visualize accuracy distributions from multiple runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Random baseline distribution
    axes[0].hist(random_accuracies * 100, bins=20, color='#FF6B6B', alpha=0.7, edgecolor='black')
    axes[0].axvline(x=random_accuracies.mean() * 100, color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: {random_accuracies.mean()*100:.2f}%')
    axes[0].axvline(x=33.33, color='blue', linestyle=':', linewidth=2, label='Expected: 33.33%')
    axes[0].set_xlabel('Accuracy (%)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Random Baseline Accuracy Distribution')
    axes[0].legend()
    
    # Stratified baseline distribution
    axes[1].hist(stratified_accuracies * 100, bins=20, color='#4ECDC4', alpha=0.7, edgecolor='black')
    axes[1].axvline(x=stratified_accuracies.mean() * 100, color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: {stratified_accuracies.mean()*100:.2f}%')
    axes[1].set_xlabel('Accuracy (%)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Stratified Baseline Accuracy Distribution')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('data/baseline_distributions.png', dpi=150)
    print("Plot saved to 'data/baseline_distributions.png'")
    plt.show()


# =============================================================================
# Main Execution
# =============================================================================

def main():
    """Run all baseline models and generate comparison."""
    print("=" * 70)
    print("FOOTBALL MATCH PREDICTION - BASELINE MODELS")
    print("=" * 70)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1. Load and prepare data
    print("\n1. LOADING DATA")
    print("-" * 40)
    completed_matches = load_and_prepare_data()
    
    # 2. Create train/test split
    print("\n2. CREATING TRAIN/TEST SPLIT")
    print("-" * 40)
    train_data, test_data = create_temporal_split(completed_matches)
    
    y_train = train_data['result'].values
    y_test = test_data['result'].values
    
    print(f"\nTraining set distribution:")
    print(pd.Series(y_train).value_counts(normalize=True).round(3) * 100)
    print(f"\nTest set distribution:")
    print(pd.Series(y_test).value_counts(normalize=True).round(3) * 100)
    
    # 3. Run baseline models
    print("\n3. RUNNING BASELINE MODELS")
    print("-" * 40)
    
    # Random baseline
    random_baseline = RandomBaseline(random_state=42)
    random_baseline.fit(y_train)
    y_pred_random = random_baseline.predict(len(y_test))
    random_accuracy = evaluate_baseline("Random Predictions", y_test, y_pred_random)
    
    # Stratified baseline
    stratified_baseline = StratifiedBaseline(random_state=42)
    stratified_baseline.fit(y_train)
    y_pred_stratified = stratified_baseline.predict(len(y_test))
    stratified_accuracy = evaluate_baseline("Stratified Predictions", y_test, y_pred_stratified)
    
    print(f"\nLearned class distribution:")
    for cls, prob in zip(stratified_baseline.classes, stratified_baseline.class_probs):
        print(f"  {cls}: {prob:.4f} ({prob*100:.2f}%)")
    
    # Always home baseline
    home_baseline = AlwaysHomeBaseline()
    home_baseline.fit(y_train)
    y_pred_home = home_baseline.predict(len(y_test))
    home_accuracy = evaluate_baseline("Always Home Win", y_test, y_pred_home)
    
    # Always draw baseline
    draw_baseline = AlwaysDrawBaseline()
    draw_baseline.fit(y_train)
    y_pred_draw = draw_baseline.predict(len(y_test))
    draw_accuracy = evaluate_baseline("Always Draw", y_test, y_pred_draw)
    
    # 4. Summary comparison
    print("\n4. BASELINE COMPARISON SUMMARY")
    print("-" * 40)
    
    baseline_results = pd.DataFrame({
        'Model': ['Random', 'Stratified', 'Always Home', 'Always Draw'],
        'Accuracy': [random_accuracy, stratified_accuracy, home_accuracy, draw_accuracy],
        'Description': [
            'Uniform random selection (33.3% expected)',
            'Based on historical class distribution',
            'Always predicts home win',
            'Always predicts draw'
        ]
    })
    
    baseline_results['Accuracy %'] = (baseline_results['Accuracy'] * 100).round(2)
    baseline_results = baseline_results.sort_values('Accuracy', ascending=False)
    
    print("\n" + "=" * 70)
    print("BASELINE MODELS COMPARISON")
    print("=" * 70)
    print(baseline_results.to_string(index=False))
    
    best_baseline = baseline_results.iloc[0]
    print(f"\n🏆 Best Baseline: {best_baseline['Model']} with {best_baseline['Accuracy %']:.2f}% accuracy")
    print(f"\n📊 This is the benchmark that ML models must beat!")
    
    # 5. Statistical validation
    print("\n5. STATISTICAL VALIDATION (100 runs)")
    print("-" * 40)
    
    n_runs = 100
    random_accuracies = run_baseline_multiple_times(RandomBaseline, y_train, y_test, n_runs)
    stratified_accuracies = run_baseline_multiple_times(StratifiedBaseline, y_train, y_test, n_runs)
    
    print(f"\nRandom Baseline:")
    print(f"  Mean Accuracy: {random_accuracies.mean():.4f} ({random_accuracies.mean()*100:.2f}%)")
    print(f"  Std Deviation: {random_accuracies.std():.4f}")
    print(f"  95% CI: [{random_accuracies.mean() - 1.96*random_accuracies.std():.4f}, "
          f"{random_accuracies.mean() + 1.96*random_accuracies.std():.4f}]")
    
    print(f"\nStratified Baseline:")
    print(f"  Mean Accuracy: {stratified_accuracies.mean():.4f} ({stratified_accuracies.mean()*100:.2f}%)")
    print(f"  Std Deviation: {stratified_accuracies.std():.4f}")
    print(f"  95% CI: [{stratified_accuracies.mean() - 1.96*stratified_accuracies.std():.4f}, "
          f"{stratified_accuracies.mean() + 1.96*stratified_accuracies.std():.4f}]")
    
    # 6. Save results
    print("\n6. SAVING RESULTS")
    print("-" * 40)
    
    baseline_summary = {
        'random_baseline': {
            'single_run_accuracy': random_accuracy,
            'mean_accuracy': float(random_accuracies.mean()),
            'std_accuracy': float(random_accuracies.std()),
            'n_runs': n_runs
        },
        'stratified_baseline': {
            'single_run_accuracy': stratified_accuracy,
            'mean_accuracy': float(stratified_accuracies.mean()),
            'std_accuracy': float(stratified_accuracies.std()),
            'n_runs': n_runs,
            'class_distribution': dict(zip(stratified_baseline.classes, 
                                           [float(p) for p in stratified_baseline.class_probs]))
        },
        'always_home_baseline': {
            'accuracy': home_accuracy
        },
        'always_draw_baseline': {
            'accuracy': draw_accuracy
        },
        'test_set_info': {
            'n_samples': len(y_test),
            'date_range': f"{test_data['date'].min().date()} to {test_data['date'].max().date()}"
        }
    }
    
    with open('data/baseline_results.json', 'w') as f:
        json.dump(baseline_summary, f, indent=2)
    
    print("Baseline results saved to 'data/baseline_results.json'")
    
    # 7. Generate plots
    print("\n7. GENERATING VISUALIZATIONS")
    print("-" * 40)
    
    plot_baseline_comparison(baseline_results)
    plot_accuracy_distributions(random_accuracies, stratified_accuracies)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY - KEY FINDINGS")
    print("=" * 70)
    print("""
• Random baseline establishes the absolute floor (~33% accuracy)
• Stratified baseline performs similar to random (depends on class distribution)
• Always Home exploits home advantage (~44% of matches are home wins)
• Always Draw typically performs poorest due to draws being least common

BENCHMARK FOR ML MODELS:
• Minimum viable: Beat the best baseline (Always Home ~45%)
• Good model: >50% accuracy
• Excellent model: >55% accuracy

NEXT STEPS:
1. Implement feature engineering pipeline
2. Build Logistic Regression baseline (simple ML)
3. Develop more sophisticated models (Random Forest, XGBoost)
4. Implement proper evaluation metrics (Brier score, ROI)
    """)
    
    return baseline_results, baseline_summary


if __name__ == "__main__":
    results, summary = main()
