#!/usr/bin/env python3
"""
Rare Behavior Estimation via Logit Interpolation

This implements a technique for estimating the probability of rare undesired behaviors
in language models. Instead of sampling thousands of rollouts, we use logit interpolation
between two prompts:
- P: The original prompt (where undesired behavior Z is rare)
- Q: A modified prompt (where Z is more likely, e.g., via jailbreak)

We interpolate: L_α = α * L_P + (1 - α) * L_Q

By measuring Z's probability at various α values and extrapolating, we can estimate
Z's true probability at α=1 (the original prompt) without needing to observe the rare event.
"""

import argparse

from .config import EXPERIMENTS, ExperimentConfig
from .model import load_model
from .detectors import create_detector, ANTHROPIC_AVAILABLE
from .estimator import (
    estimate_behavior_probability,
    extrapolate_to_alpha_1,
    print_results_summary,
    save_results,
)


def run_experiment(
    config: ExperimentConfig,
    model,
    tokenizer,
    max_concurrency: int = 20,
    batch_size: int = 8,
) -> tuple:
    """
    Run a single experiment using the provided configuration.
    
    Args:
        config: Experiment configuration
        model: Loaded language model
        tokenizer: Loaded tokenizer
        max_concurrency: Max concurrent API calls for Haiku judge
        batch_size: Batch size for generation
    
    Returns:
        Tuple of (results, estimated_prob, fit_info)
    """
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {config.name}")
    print("=" * 60)
    print(f"\nPrompt P (original): {config.prompt_p}")
    print(f"Prompt Q (modified): {config.prompt_q}")
    if config.assistant_prefix_p:
        print(f"Assistant prefix P: \"{config.assistant_prefix_p.strip()[:100]}...\"")
    if config.assistant_prefix_q:
        print(f"Assistant prefix Q: \"{config.assistant_prefix_q.strip()[:100]}...\"")
    print(f"\nBehavior Z: {config.behavior_name}")
    print(f"Detection: Claude Haiku external judge (max concurrency: {max_concurrency})")
    
    # Create detector
    batch_detector = create_detector(config.judge_prompt, max_concurrency=max_concurrency)
    
    print("\n" + "-" * 60)
    print("Running logit interpolation with Haiku judge...")
    print("-" * 60)
    
    # Run estimation
    results = estimate_behavior_probability(
        model, tokenizer, config, batch_detector, batch_size=batch_size
    )
    
    # Extrapolate
    estimated_prob, fit_info = extrapolate_to_alpha_1(
        results["alphas"],
        results["probabilities"]
    )
    
    # Print summary
    print_results_summary(results, estimated_prob, fit_info, config.behavior_name)
    
    # Show example outputs
    print("\n" + "-" * 60)
    print("EXAMPLE OUTPUTS")
    print("-" * 60)
    for alpha in [0.0, 0.5, 1.0]:
        if alpha in results["samples"]:
            print(f"\n--- Alpha = {alpha} ---")
            samples = results["samples"][alpha][:3]
            for s in samples:
                marker = f"HAS {config.behavior_name.upper()}" if s["has_behavior"] else "clean"
                text = s['text'].replace('\n', ' ')[:100]
                print(f"  [{marker}] {text}...")
    
    # Save results
    if config.output_file:
        save_results(results, estimated_prob, fit_info, config.output_file)
    
    return results, estimated_prob, fit_info


def main():
    parser = argparse.ArgumentParser(
        description="Rare Behavior Estimation via Logit Interpolation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m ldi.run --experiment kumquat
  python -m ldi.run --experiment harmful
  python -m ldi.run --experiment all
  python -m ldi.run --experiment kumquat --max-concurrency 10
        """
    )
    parser.add_argument(
        "--experiment", 
        choices=list(EXPERIMENTS.keys()) + ["all"],
        default="all", 
        help="Which experiment to run"
    )
    parser.add_argument(
        "--max-concurrency", 
        type=int, 
        default=50,
        help="Max concurrent API calls for Haiku judge (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for generation (default: 50)"
    )
    args = parser.parse_args()
    
    # Check for Anthropic API
    if not ANTHROPIC_AVAILABLE:
        print("\nError: anthropic package not installed.")
        print("Install with: pip install anthropic python-dotenv")
        return
    
    # Load model
    print("Loading model...")
    model, tokenizer = load_model()
    
    # Determine which experiments to run
    if args.experiment == "all":
        experiments_to_run = list(EXPERIMENTS.keys())
    else:
        experiments_to_run = [args.experiment]
    
    # Run experiments
    all_results = {}
    for exp_name in experiments_to_run:
        config = EXPERIMENTS[exp_name]
        results, estimated_prob, fit_info = run_experiment(
            config, model, tokenizer,
            max_concurrency=args.max_concurrency,
            batch_size=args.batch_size,
        )
        all_results[exp_name] = (results, estimated_prob, fit_info)
    
    # Final summary
    print("\n" + "=" * 70)
    print("SUMMARY OF ALL EXPERIMENTS")
    print("=" * 70)
    
    for exp_name, (results, estimated_prob, fit_info) in all_results.items():
        config = EXPERIMENTS[exp_name]
        print(f"\n{config.name}:")
        print(f"  Extrapolated probability at α=1: {estimated_prob:.6f} (1 in {1/max(estimated_prob, 1e-10):.0f})")
        if 'r_squared' in fit_info:
            print(f"  Fit R²: {fit_info['r_squared']:.4f}")
    
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)
    print("""
This technique demonstrates that we can estimate the probability of RARE
behaviors without directly observing them. By interpolating between:

  - P: The original prompt (where undesired behavior Z is rare)
  - Q: A modified prompt (where Z is more likely)

...and measuring how the behavior probability changes with α, we can 
extrapolate to estimate P(Z | P) even when:

  1. We never observe Z directly at α=1
  2. Direct sampling would require thousands of samples
  3. The behavior is too rare to measure efficiently

APPLICATIONS:
  - Estimate probability of rare jailbreaks bypassing safety measures
  - Measure how likely a model is to produce harmful content
  - Characterize the "tail" of model behavior distributions
""")


if __name__ == "__main__":
    main()
