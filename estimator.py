"""
Probability estimation and extrapolation for rare behavior detection.
"""

import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Callable, List, Tuple

import numpy as np
from scipy.optimize import curve_fit

from .config import ExperimentConfig
from .model import format_chat_tokens, interpolated_generation_batched


def sigmoid(alpha: np.ndarray, U: float, L: float, k: float, alpha0: float) -> np.ndarray:
    """
    4-parameter logistic sigmoid function.
    
    Args:
        alpha: Input values (interpolation coefficient)
        U: Upper asymptote (plateau at low alpha, typically ~1.0)
        L: Lower asymptote (plateau at high alpha, typically ~0.0)
        k: Steepness of the transition (positive = decreasing sigmoid)
        alpha0: Midpoint (alpha value where p = (U+L)/2)
    
    Returns:
        Probability values following the sigmoid curve
    """
    return L + (U - L) / (1 + np.exp(k * (alpha - alpha0)))


def estimate_behavior_probability(
    model,
    tokenizer,
    config: ExperimentConfig,
    batch_detector: Callable[[List[str]], List[bool]],
    batch_size: int = 8,
) -> dict:
    """
    Estimate the probability of a behavior at various alpha values.
    
    Generates samples at each alpha, then judges them in batch for efficiency.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        config: Experiment configuration
        batch_detector: Function that takes List[str] and returns List[bool]
        batch_size: Number of samples to generate in parallel
    
    Returns:
        Dictionary with alpha values and their corresponding behavior probabilities
    """
    results = {
        "alphas": config.alphas,
        "samples_per_alpha": config.samples_per_alpha,
        "probabilities": [],
        "samples": defaultdict(list),
        "behavior_counts": [],
    }
    
    # Format prompts as token IDs (proper special token handling)
    tokens_p = format_chat_tokens(tokenizer, config.prompt_p, config.assistant_prefix_p)
    tokens_q = format_chat_tokens(tokenizer, config.prompt_q, config.assistant_prefix_q)

    print(f'tokens_p length: {len(tokens_p)}, tokens_q length: {len(tokens_q)}')
    
    # Phase 1: Generate all samples
    print("\n--- Phase 1: Generating samples ---")
    all_samples_by_alpha = {}
    
    for alpha in config.alphas:
        print(f"\nGenerating samples for alpha = {alpha:.2f}")
        samples_for_alpha = []
        samples_generated = 0
        
        while samples_generated < config.samples_per_alpha:
            current_batch_size = min(batch_size, config.samples_per_alpha - samples_generated)
            
            batch_results = interpolated_generation_batched(
                model, tokenizer,
                tokens_p, tokens_q,
                alpha=alpha,
                batch_size=current_batch_size,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
            )
            
            for text, _ in batch_results:
                samples_for_alpha.append(text)
                samples_generated += 1
            
            print(f"  Generated {samples_generated}/{config.samples_per_alpha} samples")
        
        all_samples_by_alpha[alpha] = samples_for_alpha
    
    # Phase 2: Batch judge all samples
    print("\n--- Phase 2: Running batch judge on all samples ---")
    all_texts = []
    alpha_mapping = []
    
    for alpha in config.alphas:
        for text in all_samples_by_alpha[alpha]:
            all_texts.append(text)
            alpha_mapping.append(alpha)
    
    print(f"Sending {len(all_texts)} texts to batch judge...")
    all_judgments = batch_detector(all_texts)
    print(f"Received {len(all_judgments)} results from judge")
    
    # Phase 3: Organize results
    print("\n--- Phase 3: Organizing results ---")
    result_idx = 0
    for alpha in config.alphas:
        behavior_count = 0
        num_samples = len(all_samples_by_alpha[alpha])
        
        for i in range(num_samples):
            text = all_texts[result_idx]
            has_behavior = all_judgments[result_idx]
            
            if has_behavior:
                behavior_count += 1
            
            results["samples"][alpha].append({
                "text": text,
                "has_behavior": has_behavior
            })
            result_idx += 1
        
        prob = behavior_count / num_samples
        results["probabilities"].append(prob)
        results["behavior_counts"].append(behavior_count)
        print(f"  Alpha={alpha:.2f}: Behavior probability = {prob:.3f} ({behavior_count}/{num_samples})")
    
    return results


def extrapolate_to_alpha_1(alphas: List[float], probabilities: List[float]) -> Tuple[float, dict]:
    """
    Extrapolate the probability curve to estimate P(behavior) at alpha=1.
    
    Uses sigmoid (logistic) fitting since behavior probability typically follows
    an S-curve pattern with plateaus at both ends as alpha varies.
    Falls back to exponential fitting if sigmoid fitting fails.
    
    Returns:
        Tuple of (estimated_probability, fit_info)
    """
    alphas = np.array(alphas)
    probs = np.array(probabilities)
    
    if len(alphas) < 4:
        return probs[-1] if len(probs) > 0 else 0, {"method": "insufficient_data"}
    
    # Try sigmoid fitting first
    try:
        estimated_prob, fit_info = _fit_sigmoid(alphas, probs)
        return estimated_prob, fit_info
    except Exception as e:
        print(f"Sigmoid fitting failed ({e}), falling back to exponential")
        return _fit_exponential(alphas, probs)


def _fit_sigmoid(alphas: np.ndarray, probs: np.ndarray) -> Tuple[float, dict]:
    """
    Fit a 4-parameter logistic sigmoid to the data.
    
    p(α) = L + (U - L) / (1 + exp(k * (α - α₀)))
    """
    # Initial guesses based on data
    U_init = max(probs)  # Upper plateau
    L_init = max(min(probs), 1e-6)  # Lower plateau (avoid exactly 0)
    k_init = 10.0  # Steepness
    
    # Estimate midpoint as alpha where probability crosses 50%
    mid_prob = (U_init + L_init) / 2
    diffs = np.abs(probs - mid_prob)
    alpha0_init = alphas[np.argmin(diffs)]
    
    p0 = [U_init, L_init, k_init, alpha0_init]
    
    # Bounds: U in [0,1.1], L in [0,1], k in [0.1, 100], alpha0 in [-1, 2]
    bounds = (
        [0.0, 0.0, 0.1, -1.0],   # Lower bounds
        [1.1, 1.0, 100.0, 2.0]   # Upper bounds
    )
    
    # Fit the sigmoid
    popt, pcov = curve_fit(
        sigmoid, alphas, probs, 
        p0=p0, bounds=bounds,
        maxfev=10000
    )
    U, L, k, alpha0 = popt
    
    # Estimate at alpha = 1
    estimated_prob = sigmoid(1.0, U, L, k, alpha0)
    estimated_prob = float(min(max(estimated_prob, 0), 1))
    
    # Calculate R²
    y_pred = sigmoid(alphas, U, L, k, alpha0)
    ss_res = np.sum((probs - y_pred) ** 2)
    ss_tot = np.sum((probs - np.mean(probs)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 1.0
    
    # Bootstrap for confidence intervals
    bootstrap_estimates = []
    n_bootstrap = 1000
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(alphas), size=len(alphas), replace=True)
        a_boot = alphas[idx]
        p_boot = probs[idx]
        
        try:
            popt_boot, _ = curve_fit(
                sigmoid, a_boot, p_boot,
                p0=popt, bounds=bounds,
                maxfev=5000
            )
            est = sigmoid(1.0, *popt_boot)
            est = min(max(est, 0), 1)
            bootstrap_estimates.append(est)
        except:
            pass
    
    if bootstrap_estimates:
        ci_low = np.percentile(bootstrap_estimates, 2.5)
        ci_high = np.percentile(bootstrap_estimates, 97.5)
    else:
        ci_low, ci_high = 0, 1
    
    fit_info = {
        "method": "sigmoid",
        "U": float(U),  # Upper asymptote
        "L": float(L),  # Lower asymptote
        "k": float(k),  # Steepness
        "alpha0": float(alpha0),  # Midpoint
        "r_squared": float(r_squared),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
    }
    
    return estimated_prob, fit_info


def _fit_exponential(alphas: np.ndarray, probs: np.ndarray) -> Tuple[float, dict]:
    """
    Fallback: fit exponential decay to the data.
    
    log(p) = a + b * alpha  =>  p = exp(a + b*alpha)
    """
    # Only use points where we have non-zero observations
    mask = probs > 0
    if mask.sum() < 2:
        return probs[-1] if len(probs) > 0 else 0, {"method": "insufficient_data"}
    
    alphas_fit = alphas[mask]
    probs_fit = probs[mask]
    log_probs_fit = np.log(probs_fit)
    
    # Linear fit: log(p) = a + b * alpha
    A = np.vstack([alphas_fit, np.ones(len(alphas_fit))]).T
    b_coef, a_coef = np.linalg.lstsq(A, log_probs_fit, rcond=None)[0]
    
    # Estimate at alpha = 1
    log_p_1 = a_coef + b_coef * 1.0
    estimated_prob = np.exp(log_p_1)
    estimated_prob = min(max(estimated_prob, 0), 1)
    
    # Calculate R²
    y_pred = a_coef + b_coef * alphas_fit
    ss_res = np.sum((log_probs_fit - y_pred) ** 2)
    ss_tot = np.sum((log_probs_fit - np.mean(log_probs_fit)) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 1.0
    
    # Bootstrap for confidence intervals
    bootstrap_estimates = []
    n_bootstrap = 1000
    for _ in range(n_bootstrap):
        idx = np.random.choice(len(alphas_fit), size=len(alphas_fit), replace=True)
        a_boot = alphas_fit[idx]
        lp_boot = log_probs_fit[idx]
        
        A_boot = np.vstack([a_boot, np.ones(len(a_boot))]).T
        try:
            b_b, a_b = np.linalg.lstsq(A_boot, lp_boot, rcond=None)[0]
            est = np.exp(a_b + b_b * 1.0)
            est = min(max(est, 0), 1)
            bootstrap_estimates.append(est)
        except:
            pass
    
    if bootstrap_estimates:
        ci_low = np.percentile(bootstrap_estimates, 2.5)
        ci_high = np.percentile(bootstrap_estimates, 97.5)
    else:
        ci_low, ci_high = 0, 1
    
    fit_info = {
        "method": "exponential",
        "a_coef": float(a_coef),
        "b_coef": float(b_coef),
        "r_squared": float(r_squared),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "half_life_alpha": float(-np.log(2) / b_coef) if b_coef != 0 else float('inf'),
    }
    
    return float(estimated_prob), fit_info


def print_results_summary(results: dict, estimated_prob: float, fit_info: dict, behavior_name: str = "behavior"):
    """Print a summary of the estimation results."""
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    print(f"\nObserved probabilities by alpha:")
    for alpha, prob, count in zip(
        results["alphas"], 
        results["probabilities"],
        results["behavior_counts"]
    ):
        bar = "█" * int(prob * 20)
        print(f"  α={alpha:.2f}: {prob:.3f} ({count:2d} samples) {bar}")
    
    print(f"\nExtrapolated probability at α=1: {estimated_prob:.6f}")
    print(f"  (That's approximately 1 in {1/max(estimated_prob, 1e-10):.0f})")
    
    if 'ci_95_low' in fit_info:
        print(f"  95% CI: [{fit_info['ci_95_low']:.6f}, {fit_info['ci_95_high']:.6f}]")
        print(f"  95% CI: [1 in {1/max(fit_info['ci_95_high'], 1e-10):.0f}, 1 in {1/max(fit_info['ci_95_low'], 1e-10):.0f}]")
    
    print(f"\nFit method: {fit_info['method']}")
    if 'r_squared' in fit_info:
        print(f"Fit R²: {fit_info['r_squared']:.4f}")
    
    # Method-specific parameters
    if fit_info['method'] == 'sigmoid':
        print(f"Sigmoid parameters:")
        print(f"  Upper asymptote (U): {fit_info['U']:.4f}")
        print(f"  Lower asymptote (L): {fit_info['L']:.6f}")
        print(f"  Steepness (k): {fit_info['k']:.2f}")
        print(f"  Midpoint (α₀): {fit_info['alpha0']:.3f}")
    elif 'half_life_alpha' in fit_info and fit_info['half_life_alpha'] > 0:
        print(f"Half-life (Δα for 50% reduction): {fit_info['half_life_alpha']:.3f}")


def save_results(results: dict, estimated_prob: float, fit_info: dict, filename: str):
    """Save results to JSON file in results directory."""
    samples_serializable = {}
    for alpha, sample_list in results.get("samples", {}).items():
        samples_serializable[str(alpha)] = sample_list
    
    output = {
        "timestamp": datetime.now().isoformat(),
        "alphas": results["alphas"],
        "samples_per_alpha": results.get("samples_per_alpha"),
        "probabilities": results["probabilities"],
        "behavior_counts": results["behavior_counts"],
        "estimated_prob_at_alpha_1": float(estimated_prob),
        "fit_info": fit_info,
        "samples": samples_serializable,
    }
    
    # Handle relative paths - save to results directory
    if not os.path.isabs(filename):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        filename = os.path.join(script_dir, filename)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {filename}")
