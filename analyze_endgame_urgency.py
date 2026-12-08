"""
Does optimal Skyjo strategy change when an opponent is close to ending the
round (hidden_count near 0, which triggers Game.is_round_over())?

Earlier analysis (see STRATEGY.md) found the original 3-feature value model
is structurally blind to this: an opponent's hidden-card count only entered
through a pricing baseline that's a constant additive offset on every
candidate action this turn, so it could never change which action ranks
best. This script adds the features needed to let the model actually
condition on it:

  - min_opponent_hidden_count: fewest hidden cards among opponents
  - opponent_endgame_near: 1 if that's <= ENDGAME_HIDDEN_THRESHOLD, else 0
  - hidden_count_x_endgame: own hidden_count * opponent_endgame_near
  - near_complete_x_endgame: own near_complete_columns * opponent_endgame_near

Real Monte Carlo rollouts, real regression, real self-play — same standards
as the rest of this project. No fabricated numbers.
"""
import json
import time

from skyjo_analysis import fit_linear_value_model, generate_training_data, save_model
from skyjo_policy import self_play_generation, ValueMaximizingStrategy, head_to_head

BASE_FEATURES = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns")
URGENCY_FEATURES = BASE_FEATURES + (
    "min_opponent_hidden_count",
    "hidden_count_x_endgame",
    "near_complete_x_endgame",
)

L2 = {
    "near_complete_columns": 2000.0,
    "near_complete_x_endgame": 2000.0,   # same sparsity problem as near_complete_columns
    "hidden_count_x_endgame": 200.0,     # less sparse (depends only on opponent hidden<=1), lighter penalty
    "min_opponent_hidden_count": 0.0,
}


def main():
    print("=== Step 1: generate one real labeled dataset, fit BOTH models on it ===")
    t0 = time.time()
    rows = generate_training_data(n_states=150, n_value_samples=60, seed=7)
    print(f"generated {len(rows)} Monte-Carlo-labeled rows in {time.time()-t0:.1f}s")

    urgent_rows = [r for r in rows if r["min_opponent_hidden_count"] <= 1]
    print(f"{len(urgent_rows)}/{len(rows)} sampled states have an opponent at hidden_count<=1")

    base_fit = fit_linear_value_model(
        rows, BASE_FEATURES, target_key="mean_margin_vs_best_opponent",
        l2={"near_complete_columns": 2000.0},
    )
    urgency_fit = fit_linear_value_model(
        rows, URGENCY_FEATURES, target_key="mean_margin_vs_best_opponent", l2=L2,
    )

    print("\nbase model (3 features):")
    print(f"  R^2 = {base_fit['r_squared']:.4f}")
    print(f"  coefficients = {base_fit['coefficients']}")
    print(f"  intercept = {base_fit['intercept']:.4f}")

    print("\nurgency model (6 features, same data):")
    print(f"  R^2 = {urgency_fit['r_squared']:.4f}")
    print(f"  coefficients = {urgency_fit['coefficients']}")
    print(f"  intercept = {urgency_fit['intercept']:.4f}")

    with open("endgame_urgency_fit_comparison.json", "w") as f:
        json.dump({"base": base_fit, "urgency": urgency_fit, "n_rows": len(rows), "n_urgent_rows": len(urgent_rows)}, f, indent=2, default=str)

    print("\n=== Step 2: self-play with the urgency feature set, 4 generations ===")
    t0 = time.time()
    models = []
    for gen in range(4):
        previous = models[-1] if models else None
        model = self_play_generation(
            previous, n_states=60, n_value_samples=30,
            feature_keys=URGENCY_FEATURES, seed=42 + gen, l2=L2,
        )
        models.append(model)
        print(f"gen{gen}: {model.coefficients}  intercept={model.intercept:.4f}")
        save_model(model, f"models/urgency_gen{gen}.json")
    print(f"self-play done in {time.time()-t0:.1f}s")

    print("\n=== Step 3: does the urgency-aware final generation beat a same-skill model without it? ===")
    # Train a parallel baseline run for the same number of generations/states,
    # using ONLY the base 3 features, so the head-to-head isolates the effect
    # of the urgency features rather than just "more training."
    base_models = []
    for gen in range(4):
        previous = base_models[-1] if base_models else None
        model = self_play_generation(
            previous, n_states=60, n_value_samples=30,
            feature_keys=BASE_FEATURES, seed=42 + gen, l2={"near_complete_columns": 2000.0},
        )
        base_models.append(model)
        save_model(model, f"models/baseline_gen{gen}.json")

    h2h = head_to_head(models[-1], base_models[-1], n_games=80)
    print(f"urgency gen3 vs baseline gen3 (80 games): {h2h}")


if __name__ == "__main__":
    main()
