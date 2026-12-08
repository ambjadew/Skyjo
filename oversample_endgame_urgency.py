"""
Follow-up to analyze_endgame_urgency.py: the first pass found only 4/150
randomly-sampled states had an opponent within 1 hidden card of finishing
(opponent_endgame_near=1) -- too few to trust the fitted
hidden_count_x_endgame / near_complete_x_endgame coefficients (the base
"hidden_count" coefficient swung from +0.29 to -6.9 just from adding them,
a classic small-sample instability tell).

This script oversamples specifically for endgame-near states (by letting
rollouts run longer before snapshotting) until there's a properly powered
sample, fits on the combined pool, and bootstraps CIs for the two
interaction coefficients so we know whether they're real signal or noise.
"""
import random
import time

from skyjo import Game, GreedyStrategy, MatchSeekingStrategy, RandomStrategy
from skyjo_analysis import (
    bootstrap_coefficient_ci,
    estimate_value,
    extract_features,
    fit_linear_value_model,
)

STRATEGY_POOL = [MatchSeekingStrategy, GreedyStrategy, RandomStrategy]
URGENCY_FEATURES = (
    "expected_total_minus_best_opponent", "hidden_count", "near_complete_columns",
    "min_opponent_hidden_count", "hidden_count_x_endgame", "near_complete_x_endgame",
)
L2 = {
    "near_complete_columns": 2000.0,
    "near_complete_x_endgame": 500.0,
    "hidden_count_x_endgame": 50.0,
    "min_opponent_hidden_count": 0.0,
}


def sample_one_row(min_turns, max_turns, n_value_samples, require_urgent):
    while True:
        num_players = random.choice([2, 3, 4])
        strategies = [random.choice(STRATEGY_POOL)() for _ in range(num_players)]
        game = Game(strategies)
        game.setup_round()
        for _ in range(random.randint(min_turns, max_turns)):
            if game.is_round_over():
                break
            game.step_turn()
        if game.is_round_over():
            continue
        player_index = random.randrange(num_players)
        features = extract_features(game, player_index)
        if require_urgent and features["opponent_endgame_near"] == 0:
            continue
        value = estimate_value(game, player_index, n_samples=n_value_samples)
        return {**features, **value}


def main():
    random.seed(11)
    t0 = time.time()

    print("Sampling 150 'normal' states (turns 0-20, unfiltered, same as original)...")
    normal_rows = [sample_one_row(0, 20, 60, require_urgent=False) for _ in range(150)]
    n_urgent_in_normal = sum(1 for r in normal_rows if r["opponent_endgame_near"])
    print(f"  {n_urgent_in_normal}/150 were urgent by chance ({time.time()-t0:.1f}s elapsed)")

    print("Oversampling 150 genuinely urgent states (turns 15-40, filtered to opponent_endgame_near=1)...")
    t1 = time.time()
    urgent_rows = [sample_one_row(15, 40, 60, require_urgent=True) for _ in range(150)]
    print(f"  done in {time.time()-t1:.1f}s")

    combined = normal_rows + urgent_rows
    n_urgent_total = sum(1 for r in combined if r["opponent_endgame_near"])
    print(f"\nCombined pool: {len(combined)} rows, {n_urgent_total} urgent ({n_urgent_total/len(combined):.0%})")

    fit = fit_linear_value_model(combined, URGENCY_FEATURES, target_key="mean_margin_vs_best_opponent", l2=L2)
    print(f"\nFit on combined pool:")
    print(f"  R^2 = {fit['r_squared']:.4f}")
    print(f"  coefficients = {fit['coefficients']}")
    print(f"  intercept = {fit['intercept']:.4f}")

    print("\nBootstrapping 95% CIs (500 resamples each)...")
    for coef_name in ("hidden_count_x_endgame", "near_complete_x_endgame", "hidden_count", "min_opponent_hidden_count"):
        ci = bootstrap_coefficient_ci(
            combined, URGENCY_FEATURES, coef_name,
            target_key="mean_margin_vs_best_opponent", n_boot=500, seed=99,
        )
        print(f"  {coef_name}: point={fit['coefficients'][coef_name]:.3f}  "
              f"bootstrap mean={ci['mean']:.3f}  95% CI=({ci['ci95'][0]:.3f}, {ci['ci95'][1]:.3f})")

    print(f"\ntotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
