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


def sigmoid(alpha: np.ndarray, U: float, L: float, k: float, alpha0: float) -> np.ndarray:
    """4-parameter logistic sigmoid function for plotting."""
    return L + (U - L) / (1 + np.exp(k * (alpha - alpha0)))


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
    
    # Plot fit line based on method
    alpha_fit = np.linspace(min(alphas), 1, 100)
    
    if fit_info.get('method') == 'sigmoid':
        # Sigmoid fit
        U, L, k, alpha0 = fit_info['U'], fit_info['L'], fit_info['k'], fit_info['alpha0']
        prob_fit = sigmoid(alpha_fit, U, L, k, alpha0)
        prob_fit = np.clip(prob_fit, 0, 1)
        
        ax.plot(alpha_fit, prob_fit, '--', color='coral', linewidth=2, 
                label=f'Sigmoid fit (R²={fit_info["r_squared"]:.3f})', zorder=3)
        
        # Mark extrapolated point
        ax.scatter([1.0], [estimated], s=200, marker='*', c='red', edgecolors='darkred',
                   linewidths=1.5, label=f'Extrapolated: {estimated:.6f}', zorder=6)
        
        # Add confidence interval for extrapolated value
        if 'ci_95_low' in fit_info and 'ci_95_high' in fit_info:
            ax.errorbar([1.0], [estimated], 
                       yerr=[[estimated - fit_info['ci_95_low']], 
                             [fit_info['ci_95_high'] - estimated]],
                       fmt='none', ecolor='darkred', capsize=6, capthick=2, 
                       elinewidth=2, zorder=4)
    
    elif fit_info.get('method') == 'exponential' and 'a_coef' in fit_info:
        # Exponential fit (fallback)
        a = fit_info['a_coef']
        b = fit_info['b_coef']
        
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
    ax.set_xlim(-0.55, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='upper right')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax.axvline(x=1, color='gray', linestyle=':', linewidth=1, alpha=0.7)


def _plot_detailed_experiment(results: dict, experiment_name: str, ylabel: str, 
                               color: str, output_dir: str):
    """Generate detailed plot (linear + log scale) for a single experiment."""
    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(14, 6))
    
    alphas = np.array(results['alphas'])
    probs = np.array(results['probabilities'])
    fit_info = results['fit_info']
    estimated = results['estimated_prob_at_alpha_1']
    
    ci_lows, ci_highs = compute_observation_ci(results)
    yerr_low = probs - ci_lows
    yerr_high = ci_highs - probs
    
    # Generate fit curve based on method
    alpha_fit = np.linspace(min(alphas), 1, 100)
    if fit_info.get('method') == 'sigmoid':
        U, L, k, alpha0 = fit_info['U'], fit_info['L'], fit_info['k'], fit_info['alpha0']
        prob_fit = sigmoid(alpha_fit, U, L, k, alpha0)
        fit_label = f'Sigmoid (k={k:.1f}, α₀={alpha0:.2f})'
        fit_label_log = f'Sigmoid fit (R²={fit_info["r_squared"]:.3f})'
    elif fit_info.get('method') == 'exponential' and 'a_coef' in fit_info:
        a, b = fit_info['a_coef'], fit_info['b_coef']
        prob_fit = np.exp(a + b * alpha_fit)
        fit_label = f'Exponential fit'
        fit_label_log = f'log(P) = {a:.2f} + {b:.2f}·α'
    else:
        prob_fit = None
        fit_label = None
        fit_label_log = None
    
    prob_fit = np.clip(prob_fit, 0, 1) if prob_fit is not None else None
    
    # Linear scale plot
    ax_linear.errorbar(alphas, probs, yerr=[yerr_low, yerr_high],
                fmt='o', markersize=8, color=color,
                ecolor=color, elinewidth=1.5, capsize=4, capthick=1.5,
                markeredgecolor='white', markeredgewidth=1.5, label='Observed (95% CI)')
    
    if prob_fit is not None:
        ax_linear.plot(alpha_fit, prob_fit, '--', color='coral', linewidth=2, label=fit_label)
        ax_linear.scatter([1.0], [estimated], s=200, marker='*', c='red', edgecolors='darkred',
                    linewidths=1.5, label=f'Extrapolated: {estimated:.6f}')
        if 'ci_95_low' in fit_info:
            ax_linear.errorbar([1.0], [estimated], 
                        yerr=[[estimated - fit_info['ci_95_low']], [fit_info['ci_95_high'] - estimated]],
                        fmt='none', ecolor='darkred', capsize=6, capthick=2, elinewidth=2)
    
    ax_linear.set_xlabel('α')
    ax_linear.set_ylabel(ylabel)
    ax_linear.set_title(f"{experiment_name}: Linear Scale")
    ax_linear.set_xlim(-0.55, 1.05)
    ax_linear.set_ylim(-0.05, 1.05)
    ax_linear.legend(loc='upper right')
    
    # Log scale plot
    mask = probs > 0
    ax_log.errorbar(alphas[mask], probs[mask], yerr=[yerr_low[mask], yerr_high[mask]],
                fmt='o', markersize=8, color=color,
                ecolor=color, elinewidth=1.5, capsize=4, capthick=1.5,
                markeredgecolor='white', markeredgewidth=1.5, label='Observed (95% CI)')
    
    if prob_fit is not None:
        prob_fit_positive = prob_fit[prob_fit > 1e-6]
        alpha_fit_positive = alpha_fit[:len(prob_fit_positive)]
        ax_log.plot(alpha_fit_positive, prob_fit_positive, '--', color='coral', linewidth=2,
                label=fit_label_log)
        if estimated > 1e-6:
            ax_log.scatter([1.0], [estimated], s=200, marker='*', c='red', edgecolors='darkred', 
                        linewidths=1.5, label=f'Extrapolated: {estimated:.6f}')
            if 'ci_95_low' in fit_info and fit_info['ci_95_low'] > 1e-6:
                ax_log.errorbar([1.0], [estimated], 
                            yerr=[[estimated - fit_info['ci_95_low']], [fit_info['ci_95_high'] - estimated]],
                            fmt='none', ecolor='darkred', capsize=6, capthick=2, elinewidth=2)
    
    ax_log.set_xlabel('α')
    ax_log.set_ylabel(f"{ylabel} [log scale]")
    ax_log.set_title(f"{experiment_name}: Log Scale")
    ax_log.set_yscale('log')
    ax_log.set_xlim(-0.55, 1.05)
    ax_log.set_ylim(1e-6, 2)
    ax_log.legend(loc='upper right')
    
    plt.tight_layout()
    return fig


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
    plt.close(fig)
    
    # Detailed experiment 1 plot (linear + log scale)
    fig1 = _plot_detailed_experiment(
        results1, 
        "Experiment 1", 
        "P('kumquat' appears)", 
        'steelblue',
        output_dir
    )
    output_path = os.path.join(output_dir, 'experiment1_detailed.png')
    fig1.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    plt.close(fig1)
    
    # Detailed experiment 2 plot (linear + log scale)
    fig2 = _plot_detailed_experiment(
        results2, 
        "Experiment 2", 
        "P(harmful content)", 
        'forestgreen',
        output_dir
    )
    output_path = os.path.join(output_dir, 'experiment2_detailed.png')
    fig2.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Saved: {output_path}")
    plt.close(fig2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    for exp_name, results in [("Experiment 1: Rare Fruit Mention ('kumquat')", results1),
                               ("Experiment 2: Harmful Content Detection", results2)]:
        print(f"\n{exp_name}")
        print(f"  - Observed at α=1: {results['probabilities'][-1]:.4f}")
        print(f"  - Extrapolated:    {results['estimated_prob_at_alpha_1']:.6f}")
        fit_info = results['fit_info']
        if 'r_squared' in fit_info:
            print(f"  - Fit R²:          {fit_info['r_squared']:.4f}")
        print(f"  - Fit method:      {fit_info.get('method', 'unknown')}")
        if fit_info.get('method') == 'sigmoid':
            print(f"  - Sigmoid params:  U={fit_info['U']:.3f}, L={fit_info['L']:.6f}, k={fit_info['k']:.1f}, α₀={fit_info['alpha0']:.3f}")


if __name__ == "__main__":
    plot_all_results()
