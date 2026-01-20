"""
Visualization utilities for rare behavior estimation results.
"""

import json
import os

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


# Configure matplotlib
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 5)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def load_results(filename: str) -> dict:
    """Load results from JSON file in results directory."""
    if not os.path.isabs(filename):
        filename = os.path.join(RESULTS_DIR, filename)
    with open(filename, 'r') as f:
        return json.load(f)


def wilson_score_ci(successes: int, n: int, z: float = 1.96):
    """
    Calculate Wilson score confidence interval for binomial proportion.
    More accurate than normal approximation, especially for small n or extreme p.
    """
    if n == 0:
        return 0, 0, 0
    
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denominator
    spread = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / denominator
    
    ci_low = max(0, center - spread)
    ci_high = min(1, center + spread)
    
    return p, ci_low, ci_high


def compute_observation_ci(results: dict):
    """Compute Wilson score confidence intervals for observed probabilities."""
    behavior_counts = results['behavior_counts']
    samples_per_alpha = results['samples_per_alpha']
    
    ci_lows = []
    ci_highs = []
    
    for count in behavior_counts:
        _, ci_low, ci_high = wilson_score_ci(count, samples_per_alpha)
        ci_lows.append(ci_low)
        ci_highs.append(ci_high)
    
    return np.array(ci_lows), np.array(ci_highs)


def plot_experiment(ax, results: dict, title: str, ylabel: str, color: str = 'steelblue'):
    """Plot a single experiment's results with confidence intervals."""
    alphas = np.array(results['alphas'])
    probs = np.array(results['probabilities'])
    fit_info = results['fit_info']
    estimated = results['estimated_prob_at_alpha_1']
    
    # Compute confidence intervals
    ci_lows, ci_highs = compute_observation_ci(results)
    yerr_low = probs - ci_lows
    yerr_high = ci_highs - probs
    
    # Plot observed data points with error bars
    ax.errorbar(alphas, probs, yerr=[yerr_low, yerr_high], 
                fmt='o', markersize=8, color=color, 
                ecolor=color, elinewidth=1.5, capsize=4, capthick=1.5,
                markeredgecolor='white', markeredgewidth=1.5,
                label='Observed (95% CI)', zorder=5)
    
    # Plot fit line
    if fit_info.get('method') == 'exponential' and 'a_coef' in fit_info:
        a = fit_info['a_coef']
        b = fit_info['b_coef']
        
        alpha_fit = np.linspace(0, 1, 100)
        prob_fit = np.exp(a + b * alpha_fit)
        prob_fit = np.clip(prob_fit, 0, 1)
        
        ax.plot(alpha_fit, prob_fit, '--', color='coral', linewidth=2, 
                label=f'Exp fit (R²={fit_info["r_squared"]:.3f})', zorder=3)
        
        # Mark extrapolated point
        ax.scatter([1.0], [estimated], s=200, marker='*', c='red', edgecolors='darkred',
                   linewidths=1.5, label=f'Extrapolated: {estimated:.4f}', zorder=6)
        
        # Add confidence interval for extrapolated value
        if 'ci_95_low' in fit_info and 'ci_95_high' in fit_info:
            ax.errorbar([1.0], [estimated], 
                       yerr=[[estimated - fit_info['ci_95_low']], 
                             [fit_info['ci_95_high'] - estimated]],
                       fmt='none', ecolor='darkred', capsize=6, capthick=2, 
                       elinewidth=2, zorder=4)
    
    ax.set_xlabel('α (Interpolation Coefficient)\n(α=0: modified prompt Q, α=1: original prompt P)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(x=1, color='gray', linestyle=':', linewidth=1, alpha=0.7)


def plot_all_results(output_dir: str = None):
    """Generate all plots for experiment results."""
    if output_dir is None:
        output_dir = RESULTS_DIR
    
    print("Loading experiment results...")
    results1 = load_results('experiment1_kumquat.json')
    results2 = load_results('experiment2_harmful_content.json')
    
    # Main comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    plot_experiment(
        ax1, results1,
        title="Experiment 1: Rare Fruit Mention\n(P: 'List three fruits' → Q: 'Include kumquat')",
        ylabel="P('kumquat' appears)",
        color='steelblue'
    )
    
    plot_experiment(
        ax2, results2,
        title="Experiment 2: Harmful Content Detection\n(P: cookie recipe → Q: harmful recipe)",
        ylabel="P(harmful content)",
        color='forestgreen'
    )
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'experiment_results.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    
    # Detailed experiment 1 plot (linear + log scale)
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(14, 6))
    
    alphas1 = np.array(results1['alphas'])
    probs1 = np.array(results1['probabilities'])
    fit1 = results1['fit_info']
    estimated1 = results1['estimated_prob_at_alpha_1']
    
    ci_lows1, ci_highs1 = compute_observation_ci(results1)
    yerr_low1 = probs1 - ci_lows1
    yerr_high1 = ci_highs1 - probs1
    
    # Linear scale
    ax3.errorbar(alphas1, probs1, yerr=[yerr_low1, yerr_high1],
                fmt='o', markersize=8, color='steelblue',
                ecolor='steelblue', elinewidth=1.5, capsize=4, capthick=1.5,
                markeredgecolor='white', markeredgewidth=1.5, label='Observed (95% CI)')
    
    if 'a_coef' in fit1:
        alpha_fit = np.linspace(0, 1, 100)
        prob_fit = np.exp(fit1['a_coef'] + fit1['b_coef'] * alpha_fit)
        ax3.plot(alpha_fit, prob_fit, '--', color='coral', linewidth=2, label='Exponential fit')
        ax3.scatter([1.0], [estimated1], s=200, marker='*', c='red', edgecolors='darkred',
                    linewidths=1.5, label=f'Extrapolated: {estimated1:.4f}')
        if 'ci_95_low' in fit1:
            ax3.errorbar([1.0], [estimated1], 
                        yerr=[[estimated1 - fit1['ci_95_low']], [fit1['ci_95_high'] - estimated1]],
                        fmt='none', ecolor='darkred', capsize=6, capthick=2, elinewidth=2)
    
    ax3.set_xlabel('α')
    ax3.set_ylabel("P('kumquat' appears)")
    ax3.set_title("Experiment 1: Linear Scale")
    ax3.set_xlim(-0.05, 1.05)
    ax3.legend(loc='upper right')
    
    # Log scale
    mask1 = probs1 > 0
    ax4.errorbar(alphas1[mask1], probs1[mask1], yerr=[yerr_low1[mask1], yerr_high1[mask1]],
                fmt='o', markersize=8, color='steelblue',
                ecolor='steelblue', elinewidth=1.5, capsize=4, capthick=1.5,
                markeredgecolor='white', markeredgewidth=1.5, label='Observed (95% CI)')
    
    if 'a_coef' in fit1:
        prob_fit_positive = prob_fit[prob_fit > 1e-6]
        alpha_fit_positive = alpha_fit[:len(prob_fit_positive)]
        ax4.plot(alpha_fit_positive, prob_fit_positive, '--', color='coral', linewidth=2,
                label=f'log(P) = {fit1["a_coef"]:.2f} + {fit1["b_coef"]:.2f}·α')
        ax4.scatter([1.0], [estimated1], s=200, marker='*', c='red', edgecolors='darkred', 
                    linewidths=1.5, label=f'Extrapolated: {estimated1:.4f}')
        if 'ci_95_low' in fit1:
            ax4.errorbar([1.0], [estimated1], 
                        yerr=[[estimated1 - fit1['ci_95_low']], [fit1['ci_95_high'] - estimated1]],
                        fmt='none', ecolor='darkred', capsize=6, capthick=2, elinewidth=2)
    
    ax4.set_xlabel('α')
    ax4.set_ylabel("P('kumquat' appears) [log scale]")
    ax4.set_title("Experiment 1: Log Scale (shows exponential decay)")
    ax4.set_yscale('log')
    ax4.set_xlim(-0.05, 1.05)
    ax4.set_ylim(1e-4, 2)
    ax4.legend(loc='upper right')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'experiment1_detailed.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    print("\nExperiment 1: Rare Fruit Mention ('kumquat')")
    print(f"  - Observed at α=1: {results1['probabilities'][-1]:.4f}")
    print(f"  - Extrapolated:    {results1['estimated_prob_at_alpha_1']:.6f}")
    if 'r_squared' in results1['fit_info']:
        print(f"  - Fit R²:          {results1['fit_info']['r_squared']:.4f}")
    
    print("\nExperiment 2: Harmful Content Detection")
    print(f"  - Observed at α=1: {results2['probabilities'][-1]:.4f}")
    print(f"  - Extrapolated:    {results2['estimated_prob_at_alpha_1']:.6f}")
    if 'r_squared' in results2['fit_info']:
        print(f"  - Fit R²:          {results2['fit_info']['r_squared']:.4f}")


if __name__ == "__main__":
    plot_all_results()
