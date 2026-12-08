"""
Value-maximizing best-response policy for Skyjo, built on the fitted
LinearValueModel from skyjo_analysis.

True Nash equilibrium over Skyjo's full state space isn't computable: too
much hidden information, too large a branching factor, and with 3-4 players
"Nash equilibrium" doesn't even have the clean tractability guarantees it
has in 2-player zero-sum games. What's buildable, and the standard
substitute for exactly this kind of large stochastic imperfect-information
game, is a best-response policy: at every decision, enumerate every legal
action, estimate the resulting value of each, and take the best one.
Iterated through self-play (retraining the value model on games this policy
plays), it's the practical path toward a self-consistent, equilibrium-like
policy — and it's also the policy to read simple threshold rules off of.

The action set matches the engine exactly:
  - draw source: DECK or DISCARD
  - placement, once the drawn value v is known: SWAP(row, col) into any
    non-cleared cell, or DISCARD_AND_FLIP(row, col) at any face-down cell

Placing a known card into any cell — face-up or face-down — is fully
deterministic for the acting player's own resulting layout (whatever was
hidden there leaves the board regardless of its own value, so it never
needs to be guessed). The only genuine uncertainty is (1) which card a deck
draw turns out to be, and (2) what a flipped face-down cell reveals — both
are finite, exactly-computable expectations over the unseen-card
distribution already tracked by the engine, not something that needs Monte
Carlo sampling. So the whole thing is an exact 1-ply expectimax search with
the trained value model as the leaf evaluator — cheap enough to run at
every decision, including inside a large self-play loop.

Typical usage:

    from skyjo import Game
    from skyjo_analysis import train_value_model
    from skyjo_policy import ValueMaximizingStrategy

    model = train_value_model(n_states=200, n_value_samples=80, target_key="mean_margin_vs_best_opponent")
    strategy = ValueMaximizingStrategy(model)
    game = Game([strategy, ValueMaximizingStrategy(model)])
    result = game.play_game()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from skyjo import COLS, ROWS, ActionType, DrawSource, GameState, Layout, Strategy
from skyjo_analysis import LinearValueModel, features_from_layout, mean_unseen_value, opponent_baselines


def _unseen_distribution(unseen_counts) -> list[tuple[int, float]]:
    """[(value, probability), ...] over every currently-unseen card value."""
    total = sum(unseen_counts.values())
    if total == 0:
        return []
    return [(value, count / total) for value, count in unseen_counts.items() if count > 0]


def _column_contribution(cell_states: list[tuple[bool, Optional[int]]]) -> tuple[int, int, bool, bool]:
    """cell_states: [(face_up, value_or_None), ...] for one column's 3 cells.
    Returns (visible_sum_contribution, hidden_count_contribution,
    is_near_complete, clears_now)."""
    face_up_values = [v for up, v in cell_states if up]
    hidden = sum(1 for up, _ in cell_states if not up)
    if len(face_up_values) == 3 and len(set(face_up_values)) == 1:
        return 0, 0, False, True
    is_near_complete = len(face_up_values) == 2 and hidden == 1 and face_up_values[0] == face_up_values[1]
    return sum(face_up_values), hidden, is_near_complete, False


def features_after_single_cell_change(
    layout: Layout, row: int, col: int, new_value: int, mean_unseen: float, base_features: dict
) -> dict:
    """Exact resulting features from turning one cell face-up with a known
    value — covers both SWAP (into any cell) and FLIP (revealing a face-down
    one): both end with that cell face-up holding a known value, and that's
    the only thing that can change. Computed as a cheap delta against the
    3 cells of the affected column only, instead of cloning the whole
    layout and rescanning every column.

    expected_total_score's delta is just d_visible + d_hidden * mean_unseen
    (reusing the already-verified visible_sum/hidden_count deltas) — a cell
    that goes from face-down (priced at mean_unseen) to face-up at new_value
    changes expected_total_score by (new_value - mean_unseen) in the simple
    case, generalized here through the same column-local delta that already
    handles every column-clear edge case correctly."""
    before_states = [
        (layout.grid[r][col].face_up, layout.grid[r][col].card.value if layout.grid[r][col].face_up else None)
        for r in range(ROWS)
    ]
    after_states = list(before_states)
    after_states[row] = (True, new_value)

    vs_before, hc_before, nc_before, _ = _column_contribution(before_states)
    vs_after, hc_after, nc_after, _ = _column_contribution(after_states)

    d_visible = vs_after - vs_before
    d_hidden = hc_after - hc_before
    d_near_complete = int(nc_after) - int(nc_before)
    d_expected_total = d_visible + d_hidden * mean_unseen
    endgame_near = base_features["opponent_endgame_near"]  # unaffected by your own action

    return {
        "visible_sum": base_features["visible_sum"] + d_visible,
        "hidden_count": base_features["hidden_count"] + d_hidden,
        "visible_sum_minus_best_opponent": base_features["visible_sum_minus_best_opponent"] + d_visible,
        "near_complete_columns": base_features["near_complete_columns"] + d_near_complete,
        "expected_total_score": base_features["expected_total_score"] + d_expected_total,
        "expected_total_minus_best_opponent": base_features["expected_total_minus_best_opponent"] + d_expected_total,
        "min_opponent_hidden_count": base_features["min_opponent_hidden_count"],
        "opponent_endgame_near": endgame_near,
        "hidden_count_x_endgame": base_features["hidden_count_x_endgame"] + d_hidden * endgame_near,
        "near_complete_x_endgame": base_features["near_complete_x_endgame"] + d_near_complete * endgame_near,
    }


@dataclass
class ActionValue:
    action_type: str  # "swap" or "discard_and_flip"
    position: tuple[int, int]
    value: float


def evaluate_swap_actions(state: GameState, drawn_value: int, model: LinearValueModel) -> list[ActionValue]:
    """Exact value of SWAP(row, col) for every non-cleared cell — deterministic,
    no expectation needed, since the card going in is known and whatever
    comes out leaves the layout regardless of its own value."""
    layout = state.players[state.player_index].layout
    mean_unseen = mean_unseen_value(state.unseen_counts)
    best_visible, best_expected_total, min_opp_hidden = opponent_baselines(state.players, state.player_index, mean_unseen)
    base_features = features_from_layout(layout, best_visible, best_expected_total, mean_unseen, min_opp_hidden)
    results = []
    for r in range(ROWS):
        for c in range(COLS):
            if layout.grid[r][c].cleared:
                continue
            features = features_after_single_cell_change(layout, r, c, drawn_value, mean_unseen, base_features)
            results.append(ActionValue("swap", (r, c), model.predict(features)))
    return results


def evaluate_flip_actions(state: GameState, model: LinearValueModel) -> list[ActionValue]:
    """Expected value of DISCARD_AND_FLIP(row, col) for every face-down cell,
    exactly averaged over the finite unseen-value distribution (what the
    flip could reveal) rather than sampled — there are only ~14 distinct
    values, so this is cheap and exact."""
    layout = state.players[state.player_index].layout
    mean_unseen = mean_unseen_value(state.unseen_counts)
    best_visible, best_expected_total, min_opp_hidden = opponent_baselines(state.players, state.player_index, mean_unseen)
    base_features = features_from_layout(layout, best_visible, best_expected_total, mean_unseen, min_opp_hidden)
    distribution = _unseen_distribution(state.unseen_counts)
    results = []
    for r, c in layout.face_down_positions():
        expected_value = 0.0
        for value, prob in distribution:
            features = features_after_single_cell_change(layout, r, c, value, mean_unseen, base_features)
            expected_value += prob * model.predict(features)
        results.append(ActionValue("discard_and_flip", (r, c), expected_value))
    return results


def best_response_value(state: GameState, drawn_value: int, model: LinearValueModel, maximize: bool) -> ActionValue:
    """Best placement action for a known drawn card value: evaluate every
    legal SWAP and (if any face-down cells remain) DISCARD_AND_FLIP, and
    return whichever minimizes (or, if maximize=True, maximizes) the
    predicted value — e.g. minimize predicted margin, or maximize predicted
    win probability, depending on which target the model was trained on."""
    candidates = evaluate_swap_actions(state, drawn_value, model) + evaluate_flip_actions(state, model)
    chooser = max if maximize else min
    return chooser(candidates, key=lambda c: c.value)


def best_draw_source(state: GameState, model: LinearValueModel, maximize: bool) -> dict:
    """Compare drawing from the discard (known value) against drawing from
    the deck (an exact expectation of best_response_value over every
    possible deck draw, weighted by the unseen-card distribution)."""
    distribution = _unseen_distribution(state.unseen_counts)
    deck_expected = sum(
        prob * best_response_value(state, value, model, maximize).value for value, prob in distribution
    )

    discard_best = None
    if state.discard_top is not None:
        discard_best = best_response_value(state, state.discard_top.value, model, maximize)

    if discard_best is None:
        source = DrawSource.DECK
    else:
        better_is_discard = (discard_best.value >= deck_expected) if maximize else (discard_best.value <= deck_expected)
        source = DrawSource.DISCARD if better_is_discard else DrawSource.DECK

    return {
        "source": source,
        "discard_value": discard_best.value if discard_best else None,
        "deck_expected_value": deck_expected,
    }


class ValueMaximizingStrategy(Strategy):
    """Best-response-to-value policy: at every decision, evaluate every legal
    action's predicted value via a trained LinearValueModel and take the best
    one. Not a true Nash equilibrium, but the practical substitute for one in
    a game this size — and the policy to read simple rules off of."""

    def __init__(self, model: LinearValueModel, maximize: Optional[bool] = None):
        self.model = model
        self.maximize = (model.target == "win_probability") if maximize is None else maximize

    def choose_draw_source(self, state: GameState) -> DrawSource:
        return best_draw_source(state, self.model, self.maximize)["source"]

    def choose_action(self, state: GameState) -> ActionType:
        best = best_response_value(state, state.drawn_card.value, self.model, self.maximize)
        return ActionType.SWAP if best.action_type == "swap" else ActionType.DISCARD_AND_FLIP

    def choose_swap_position(self, state: GameState) -> tuple[int, int]:
        candidates = evaluate_swap_actions(state, state.drawn_card.value, self.model)
        chooser = max if self.maximize else min
        return chooser(candidates, key=lambda c: c.value).position

    def choose_flip_position(self, state: GameState) -> tuple[int, int]:
        candidates = evaluate_flip_actions(state, self.model)
        if not candidates:
            return (0, 0)
        chooser = max if self.maximize else min
        return chooser(candidates, key=lambda c: c.value).position


def self_play_generation(
    previous_model: Optional[LinearValueModel],
    n_states: int = 80,
    n_value_samples: int = 50,
    target_key: str = "mean_margin_vs_best_opponent",
    feature_keys: tuple[str, ...] = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns"),
    seed: Optional[int] = None,
    l2: "float | dict[str, float]" = 2000.0,
) -> LinearValueModel:
    """Train one generation of the value model. Generation 0 (previous_model
    is None) uses the existing Match/Greedy/Random baseline mix; every later
    generation is trained on games where EVERY player plays the previous
    generation's ValueMaximizingStrategy — self-play, so the value estimates
    (and the policy built on them) become progressively self-consistent
    instead of just "good against naive opponents."

    l2 defaults to penalizing near_complete_columns specifically (passed
    through as {"near_complete_columns": l2} when a single number is given,
    or used as-is when already a dict): it's a rare binary feature, so with
    a small self-play sample it can land on an arbitrarily large coefficient
    that fits those few rows but is mostly noise — that's exactly what
    produced a -12.3 weight whose incentives made a generation refuse to
    ever finish a column (resolving the match looked worse than leaving it
    pending forever), hanging every round. The other features aren't
    penalized by default since they're backed by every state, not just the
    rare ones. See fit_linear_value_model for the mechanics."""
    from skyjo_analysis import fit_linear_value_model, generate_training_data

    strategy_pool = None if previous_model is None else [lambda m=previous_model: ValueMaximizingStrategy(m)]
    rows = generate_training_data(
        n_states=n_states, n_value_samples=n_value_samples, seed=seed, strategy_pool=strategy_pool
    )
    l2_arg = l2 if isinstance(l2, dict) else {"near_complete_columns": l2}
    fit = fit_linear_value_model(rows, feature_keys, target_key=target_key, l2=l2_arg)
    return LinearValueModel(
        feature_keys=fit["feature_keys"], coefficients=fit["coefficients"], intercept=fit["intercept"], target=target_key
    )


def run_self_play(
    n_generations: int = 3,
    n_states: int = 80,
    n_value_samples: int = 50,
    seed: Optional[int] = None,
) -> list[LinearValueModel]:
    """Run several self-play generations, printing each one's coefficients so
    convergence (or lack of it) is visible as it happens."""
    models = []
    for gen in range(n_generations):
        previous = models[-1] if models else None
        gen_seed = None if seed is None else seed + gen
        model = self_play_generation(previous, n_states=n_states, n_value_samples=n_value_samples, seed=gen_seed)
        models.append(model)
        print(f"generation {gen}: {model.coefficients}  intercept={model.intercept:.4f}")
    return models


def head_to_head(model_a: LinearValueModel, model_b: LinearValueModel, n_games: int = 40) -> dict:
    """Win counts between two generations' policies, head to head."""
    from skyjo import simulate_matches

    wins = simulate_matches(
        [lambda: ValueMaximizingStrategy(model_a), lambda: ValueMaximizingStrategy(model_b)], n_games=n_games
    )
    return {"model_a_wins": wins.get(0, 0), "model_b_wins": wins.get(1, 0), "n_games": n_games}


if __name__ == "__main__":
    from skyjo import Game, GreedyStrategy, MatchSeekingStrategy, RandomStrategy, simulate_matches
    from skyjo_analysis import train_value_model

    model = train_value_model(
        n_states=120, n_value_samples=60, target_key="mean_margin_vs_best_opponent", seed=3
    )
    print("trained model:", model)

    wins = simulate_matches(
        [lambda: ValueMaximizingStrategy(model), MatchSeekingStrategy, GreedyStrategy, RandomStrategy],
        n_games=60,
    )
    print("win counts by seat (0=ValueMaximizing, 1=MatchSeeking, 2=Greedy, 3=Random):", wins)
