"""
Game-value estimation for Skyjo, built on top of skyjo.py.

Skyjo's true state space is too large to enumerate into a lookup table, so
values are generated on demand for whatever state you're actually at: given
a live Game mid-round, sample a plausible determinization of the hidden
cards (consistent with what's publicly known), roll it forward many times
under a chosen strategy profile, and average the outcomes. That average is
the Monte Carlo estimate of that state's value.

Typical usage:

    from skyjo import Game, GreedyStrategy
    from skyjo_analysis import estimate_value

    game = Game([GreedyStrategy(), GreedyStrategy()])
    game.setup_round()
    for _ in range(5):
        game.step_turn()

    value = estimate_value(game, player_index=0, n_samples=300)
    print(value)
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from skyjo import COLS, ROWS, Card, Game, GreedyStrategy, MatchSeekingStrategy, RandomStrategy, RoundResult, Strategy


def clone_game(game: Game) -> Game:
    return copy.deepcopy(game)


def determinize(game: Game) -> Game:
    """Clone the game and reshuffle every currently-unknown card (deck + any
    face-down cell, including the acting player's own) into a fresh random
    arrangement consistent with the public counts. Face-up cards and the
    discard pile, being public knowledge, are left untouched."""
    clone = clone_game(game)

    hidden_cells = [
        cell
        for player in clone.players
        for cell in player.layout.all_cells()
        if not cell.cleared and not cell.face_up
    ]
    pool: list[Card] = [cell.card for cell in hidden_cells]
    pool.extend(clone.deck.remaining_cards())
    random.shuffle(pool)

    n_deck = len(clone.deck)
    clone.deck.set_order(pool[:n_deck])
    for cell, card in zip(hidden_cells, pool[n_deck:]):
        cell.card = card

    return clone


def rollout_round(game: Game, strategies: Optional[list[Strategy]] = None, max_turns: int = 400) -> RoundResult:
    """Play a determinized clone forward to the end of the current round.

    max_turns is a safety valve, not normal gameplay: real rounds under any
    policy tried so far finish in well under 100 turns, but a future
    self-play generation's fitted coefficients could in principle create a
    state where no one is ever predicted to benefit from revealing their
    last cards (this already happened once: an overfit near_complete_columns
    coefficient from a small sample made finishing a column look worse than
    leaving it unresolved forever, so the round never ended). If the cap is
    hit, force the round to end and score it as-is rather than hang --
    Layout.score() already counts every still-hidden card at its real value,
    so no reveal step is needed to score fairly."""
    if strategies is not None:
        for player, strategy in zip(game.players, strategies):
            player.strategy = strategy
    turns = 0
    while not game.is_round_over() and turns < max_turns:
        game.step_turn()
        turns += 1
    if game.finisher_index is None:
        game.finisher_index = game.current_player_index
    return game.score_round()


def estimate_value(
    game: Game,
    player_index: int,
    n_samples: int = 200,
    strategies: Optional[list[Strategy]] = None,
) -> dict:
    """Monte Carlo value of the current state for one player: run n_samples
    determinized rollouts to the end of the round and average the outcomes.

    strategies, if given, overrides every player's strategy for the
    rollouts only (the real game's strategies are untouched) — use this to
    ask "what is this state worth if everyone plays policy X from here."
    """
    own_name = game.players[player_index].name
    scores, margins, wins = [], [], 0

    for _ in range(n_samples):
        sample = determinize(game)
        result = rollout_round(sample, strategies)
        own_score = result.scores[own_name]
        other_scores = [v for name, v in result.scores.items() if name != own_name]

        scores.append(own_score)
        margins.append(own_score - min(other_scores))
        if own_score <= min(result.scores.values()):
            wins += 1

    return {
        "player": own_name,
        "mean_score": sum(scores) / n_samples,
        "mean_margin_vs_best_opponent": sum(margins) / n_samples,
        "win_probability": wins / n_samples,
        "n_samples": n_samples,
    }


def count_near_complete_columns(layout) -> int:
    """Columns one card away from clearing: 2 face-up cards sharing a value,
    1 face-down slot still open in that column."""
    count = 0
    for c in range(COLS):
        column = [layout.grid[r][c] for r in range(ROWS)]
        if any(cell.cleared for cell in column):
            continue
        face_up = [cell for cell in column if cell.face_up]
        face_down = [cell for cell in column if not cell.face_up]
        if len(face_up) == 2 and len(face_down) == 1 and face_up[0].card.value == face_up[1].card.value:
            count += 1
    return count


def mean_unseen_value(unseen_counts) -> float:
    """Expected value of a single unseen card, given everything currently
    public (deck + every face-down cell across every player). ~5.07 for a
    full, untouched 150-card deck, drifting as cards get revealed/discarded."""
    total = sum(unseen_counts.values())
    if total == 0:
        return 0.0
    return sum(value * count for value, count in unseen_counts.items()) / total


def opponent_baselines(players, player_index: int, mean_unseen: float) -> tuple[float, float, int]:
    """(best opponent visible sum, best opponent EXPECTED total score, fewest
    hidden cards among opponents) — the second prices each opponent's own
    hidden cards at mean_unseen too, instead of implicitly treating them as
    worth 0. The third is the real trigger for Game.is_round_over(): once any
    player (opponent or you) hits hidden_count 0, the round forces everyone
    else to take exactly one more turn — this is how close that is."""
    visible_sums, expected_totals, hidden_counts = [], [], []
    for i, p in enumerate(players):
        if i == player_index:
            continue
        v = sum(p.layout.visible_values())
        h = len(p.layout.face_down_positions())
        visible_sums.append(v)
        expected_totals.append(v + h * mean_unseen)
        hidden_counts.append(h)
    if not visible_sums:
        return 0.0, 0.0, 0
    return min(visible_sums), min(expected_totals), min(hidden_counts)


ENDGAME_HIDDEN_THRESHOLD = 1


def features_from_layout(
    layout,
    best_opponent_visible: float,
    best_opponent_expected_total: float,
    mean_unseen: float,
    min_opponent_hidden_count: int = 99,
) -> dict:
    """Cheap, directly-observable features for a value-function regression,
    computed from any layout (including a hypothetical one built to evaluate
    a candidate action, not just a live game's actual current layout).

    expected_total_score prices every hidden card at mean_unseen rather than
    implicitly at 0 — without this, a policy built on visible_sum alone will
    see "swap a mediocre drawn card into a hidden slot" as pure cost (it only
    sees the value added, never the ~5-point average it's replacing), and
    will refuse to ever touch hidden cards once its known cards are already
    better than average. That bug is exactly what made self-play rounds
    never terminate — see expected_total_minus_best_opponent below.

    min_opponent_hidden_count/opponent_endgame_near capture how close the
    nearest opponent is to triggering Game.is_round_over() (hidden_count 0
    for any player ends the round after one more turn each) — a real
    strategic trigger the earlier 6-feature model couldn't see at all, since
    opponent_baselines previously only folded opponent hidden counts into a
    pricing baseline that cancels out of every within-turn comparison.
    hidden_count_x_endgame and near_complete_x_endgame let the regression
    learn whether holding hidden cards, or a pending near-complete column,
    is worth something different when the round might end before you get
    another turn to act on it.
    """
    visible_sum = sum(layout.visible_values())
    hidden_count = len(layout.face_down_positions())
    near_complete = count_near_complete_columns(layout)
    expected_total = visible_sum + hidden_count * mean_unseen
    endgame_near = 1 if min_opponent_hidden_count <= ENDGAME_HIDDEN_THRESHOLD else 0
    return {
        "visible_sum": visible_sum,
        "hidden_count": hidden_count,
        "visible_sum_minus_best_opponent": visible_sum - best_opponent_visible,
        "near_complete_columns": near_complete,
        "expected_total_score": expected_total,
        "expected_total_minus_best_opponent": expected_total - best_opponent_expected_total,
        "min_opponent_hidden_count": min_opponent_hidden_count,
        "opponent_endgame_near": endgame_near,
        "hidden_count_x_endgame": hidden_count * endgame_near,
        "near_complete_x_endgame": near_complete * endgame_near,
    }


def extract_features(game: Game, player_index: int) -> dict:
    player = game.players[player_index]
    unseen = game.counter.unseen(game.deck, game.discard, game.players)
    mean_unseen = mean_unseen_value(unseen)
    best_visible, best_expected_total, min_opp_hidden = opponent_baselines(game.players, player_index, mean_unseen)
    return features_from_layout(player.layout, best_visible, best_expected_total, mean_unseen, min_opp_hidden)


def generate_training_data(
    n_states: int = 60,
    n_value_samples: int = 60,
    seed: Optional[int] = None,
    strategy_pool: Optional[list] = None,
) -> list[dict]:
    """Sample random mid-round states and label each with its Monte Carlo value."""
    if seed is not None:
        random.seed(seed)
    strategy_pool = strategy_pool or [MatchSeekingStrategy, GreedyStrategy, RandomStrategy]
    rows = []

    while len(rows) < n_states:
        num_players = random.choice([2, 3, 4])
        strategies = [random.choice(strategy_pool)() for _ in range(num_players)]
        game = Game(strategies)
        game.setup_round()

        for _ in range(random.randint(0, 20)):
            if game.is_round_over():
                break
            game.step_turn()
        if game.is_round_over():
            continue

        player_index = random.randrange(num_players)
        features = extract_features(game, player_index)
        value = estimate_value(game, player_index, n_samples=n_value_samples)
        rows.append({**features, **value})

    return rows


def generate_training_data_oversampled(
    n_states: int = 150,
    n_value_samples: int = 80,
    positive_fraction: float = 0.5,
    seed: Optional[int] = None,
    strategy_pool: Optional[list] = None,
    max_attempts: Optional[int] = None,
) -> list[dict]:
    """Like generate_training_data, but deliberately oversamples states that
    have at least one near-complete column (~17% of states under uniform
    sampling) so the regression has enough of them to pin the coefficient
    down precisely, instead of relying on how often they happen to turn up.

    The feature check (free: just inspects the layout) runs before the
    expensive Monte Carlo rollout, so only accepted states pay for labeling.
    Note: this changes the sampled distribution, so the resulting coefficient
    describes "near-complete columns vs. everything else" more precisely,
    not necessarily the population-average effect under natural play.
    """
    if seed is not None:
        random.seed(seed)
    strategy_pool = strategy_pool or [MatchSeekingStrategy, GreedyStrategy, RandomStrategy]
    n_positive_target = round(n_states * positive_fraction)
    n_negative_target = n_states - n_positive_target
    max_attempts = max_attempts or n_states * 300

    positive_rows: list[dict] = []
    negative_rows: list[dict] = []
    attempts = 0

    while (len(positive_rows) < n_positive_target or len(negative_rows) < n_negative_target) and attempts < max_attempts:
        attempts += 1
        num_players = random.choice([2, 3, 4])
        strategies = [random.choice(strategy_pool)() for _ in range(num_players)]
        game = Game(strategies)
        game.setup_round()

        for _ in range(random.randint(0, 20)):
            if game.is_round_over():
                break
            game.step_turn()
        if game.is_round_over():
            continue

        player_index = random.randrange(num_players)
        features = extract_features(game, player_index)
        is_positive = features["near_complete_columns"] > 0

        if is_positive and len(positive_rows) >= n_positive_target:
            continue
        if not is_positive and len(negative_rows) >= n_negative_target:
            continue

        value = estimate_value(game, player_index, n_samples=n_value_samples)
        row = {**features, **value}
        (positive_rows if is_positive else negative_rows).append(row)

    rows = positive_rows + negative_rows
    random.shuffle(rows)
    return rows


def bootstrap_coefficient_ci(
    rows: list[dict],
    feature_keys: tuple[str, ...],
    coef_name: str,
    target_key: str = "win_probability",
    weight_key: Optional[str] = None,
    n_boot: int = 500,
    seed: Optional[int] = None,
) -> dict:
    """Bootstrap 95% CI for one coefficient, to see whether oversampling
    actually tightens the estimate rather than just moving it."""
    if seed is not None:
        random.seed(seed)
    n = len(rows)
    estimates = []
    for _ in range(n_boot):
        sample = [rows[random.randrange(n)] for _ in range(n)]
        fit = fit_linear_value_model(sample, feature_keys, target_key=target_key, weight_key=weight_key)
        estimates.append(fit["coefficients"][coef_name])
    estimates.sort()
    lo = estimates[int(0.025 * n_boot)]
    hi = estimates[int(0.975 * n_boot)]
    return {
        "coef_name": coef_name,
        "mean": sum(estimates) / n_boot,
        "ci95": (lo, hi),
        "width": hi - lo,
        "n_boot": n_boot,
    }


def add_ipw_weights(
    rows: list[dict],
    natural_positive_rate: float,
    sampled_positive_rate: float,
    feature_name: str = "near_complete_columns",
    weight_key: str = "ipw_weight",
) -> list[dict]:
    """Inverse-probability weights that undo the distribution shift from
    oversampling: a positive row gets down-weighted by how much more likely
    it was to be picked than it would be under natural sampling, and
    negative rows are up-weighted to match. Fitting with these weights
    corrects the attenuation oversampling introduces, while still benefiting
    from the extra positive examples' lower variance."""
    weighted_rows = []
    for row in rows:
        is_positive = row[feature_name] > 0
        weight = (
            natural_positive_rate / sampled_positive_rate
            if is_positive
            else (1 - natural_positive_rate) / (1 - sampled_positive_rate)
        )
        weighted_rows.append({**row, weight_key: weight})
    return weighted_rows


def fit_linear_value_model(
    rows: list[dict],
    feature_keys: tuple[str, ...],
    target_key: str = "win_probability",
    weight_key: Optional[str] = None,
    l2: "float | dict[str, float]" = 0.0,
) -> dict:
    """Least-squares fit of target_key on feature_keys; reports R^2 and coefficients.

    If weight_key is given, each row is weighted by row[weight_key] (weighted
    least squares) — use this with add_ipw_weights to correct for oversampling.

    l2 is a ridge penalty applied in standardized feature space (every
    feature rescaled to unit variance before the penalty, so one feature's
    scale doesn't make it cheaper or more expensive to shrink than another's).
    Pass a single number to penalize every feature equally, or a dict
    ({feature_key: penalty}, default 0 for any key left out) to penalize some
    features harder than others. A uniform penalty is the wrong tool for a
    rare binary feature backed by only a handful of positive examples (e.g.
    near_complete_columns in a small self-play sample): cranking a single
    shared l2 up far enough to tame its runaway coefficient also crushes the
    well-supported continuous features' real signal (R^2 fell from 0.60 to
    0.29 by l2=100 while near_complete_columns was still at -2.6, nowhere
    near tame). A per-feature penalty squeezes only the sparse feature hard
    while leaving the others close to their unregularized fit — this is what
    produced the original -12.3 near_complete_columns weight whose incentives
    made a self-play generation refuse to ever finish a column, hanging
    every round. l2=0 (or {}) recovers plain (unregularized) least squares.
    """
    import numpy as np

    X = np.array([[row[k] for k in feature_keys] for row in rows], dtype=float)
    y = np.array([row[target_key] for row in rows], dtype=float)
    w = np.array([row[weight_key] for row in rows], dtype=float) if weight_key is not None else np.ones(len(rows))

    if isinstance(l2, dict):
        l2_vec = np.array([l2.get(k, 0.0) for k in feature_keys], dtype=float)
    else:
        l2_vec = np.full(len(feature_keys), float(l2))

    w_sum = w.sum()
    mean_x = (w[:, None] * X).sum(axis=0) / w_sum
    mean_y = (w * y).sum() / w_sum

    Xc = X - mean_x
    yc = y - mean_y

    std_x = np.sqrt((w[:, None] * Xc**2).sum(axis=0) / w_sum)
    std_x[std_x == 0] = 1.0
    Xs = Xc / std_x

    sqrt_w = np.sqrt(w)[:, None]
    Xsw = Xs * sqrt_w
    A = Xsw.T @ Xsw + np.diag(l2_vec)
    b = Xsw.T @ (yc * sqrt_w[:, 0])
    coeffs_std = np.linalg.solve(A, b)

    coeffs_orig = coeffs_std / std_x
    intercept = float(mean_y - coeffs_orig @ mean_x)

    preds = X @ coeffs_orig + intercept
    ss_res = float(np.sum(w * (y - preds) ** 2))
    ss_tot = float(np.sum(w * (y - mean_y) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "target": target_key,
        "feature_keys": feature_keys,
        "coefficients": dict(zip(feature_keys, coeffs_orig.tolist())),
        "intercept": intercept,
        "r_squared": r_squared,
        "n": len(rows),
    }


@dataclass
class LinearValueModel:
    """A fast, approximate V(state), fitted offline against Monte Carlo rollouts.

    Trained once (expensive: it has to generate rollout-labeled states), then
    reused for instant value lookups (cheap: it's just a dot product) instead
    of re-running estimate_value's rollouts at every state you care about.
    """

    feature_keys: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float
    target: str

    def predict(self, features: dict) -> float:
        value = self.intercept + sum(self.coefficients[k] * features[k] for k in self.feature_keys)
        if self.target == "win_probability":
            value = min(1.0, max(0.0, value))
        return value


def train_value_model(
    feature_keys: tuple[str, ...] = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns"),
    target_key: str = "win_probability",
    n_states: int = 150,
    n_value_samples: int = 80,
    seed: Optional[int] = None,
) -> LinearValueModel:
    rows = generate_training_data(n_states=n_states, n_value_samples=n_value_samples, seed=seed)
    fit = fit_linear_value_model(rows, feature_keys, target_key=target_key)
    return LinearValueModel(
        feature_keys=fit["feature_keys"],
        coefficients=fit["coefficients"],
        intercept=fit["intercept"],
        target=target_key,
    )


@dataclass
class LogisticValueModel:
    """Like LinearValueModel, but squashed through a sigmoid so predictions stay
    in [0,1] and curve toward the extremes instead of overshooting them."""

    feature_keys: tuple[str, ...]
    coefficients: dict[str, float]
    intercept: float
    feature_mean: dict[str, float]
    feature_std: dict[str, float]
    r_squared: float

    def predict(self, features: dict) -> float:
        z = self.intercept
        for k in self.feature_keys:
            standardized = (features[k] - self.feature_mean[k]) / self.feature_std[k]
            z += self.coefficients[k] * standardized
        return 1.0 / (1.0 + math.exp(-z))


def fit_logistic_value_model(
    rows: list[dict],
    feature_keys: tuple[str, ...],
    target_key: str = "win_probability",
    lr: float = 0.5,
    n_iters: int = 3000,
    l2: float = 1e-4,
) -> LogisticValueModel:
    """Gradient-descent logistic fit against a continuous [0,1] target (our
    rollout-estimated win probabilities, not binary labels — the cross-entropy
    gradient works the same way for soft targets)."""
    import numpy as np

    X_raw = np.array([[row[k] for k in feature_keys] for row in rows], dtype=float)
    y = np.clip(np.array([row[target_key] for row in rows], dtype=float), 1e-3, 1 - 1e-3)

    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0)
    std[std == 0] = 1.0
    X = (X_raw - mean) / std

    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(n_iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
        grad_w = X.T @ (p - y) / n + l2 * w
        grad_b = float(np.sum(p - y) / n)
        w -= lr * grad_w
        b -= lr * grad_b

    preds = 1.0 / (1.0 + np.exp(-(X @ w + b)))
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return LogisticValueModel(
        feature_keys=feature_keys,
        coefficients=dict(zip(feature_keys, w.tolist())),
        intercept=float(b),
        feature_mean=dict(zip(feature_keys, mean.tolist())),
        feature_std=dict(zip(feature_keys, std.tolist())),
        r_squared=r_squared,
    )


def train_logistic_value_model(
    feature_keys: tuple[str, ...] = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns"),
    n_states: int = 150,
    n_value_samples: int = 80,
    seed: Optional[int] = None,
    lr: float = 0.5,
    n_iters: int = 3000,
) -> LogisticValueModel:
    rows = generate_training_data(n_states=n_states, n_value_samples=n_value_samples, seed=seed)
    return fit_logistic_value_model(rows, feature_keys, target_key="win_probability", lr=lr, n_iters=n_iters)


_MODEL_CLASSES = {"linear": LinearValueModel, "logistic": LogisticValueModel}


def save_model(model, path: str) -> None:
    """Persist a trained LinearValueModel/LogisticValueModel to JSON, so you
    can train once (expensive) and reuse the fitted values later (instant)
    without retraining in every notebook/session that wants them."""
    kind = next(name for name, cls in _MODEL_CLASSES.items() if isinstance(model, cls))
    payload = {"kind": kind, **asdict(model)}
    payload["feature_keys"] = list(payload["feature_keys"])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


def load_model(path: str):
    payload = json.loads(Path(path).read_text())
    cls = _MODEL_CLASSES[payload.pop("kind")]
    payload["feature_keys"] = tuple(payload["feature_keys"])
    return cls(**payload)


def approximate_value(game: Game, player_index: int, model: LinearValueModel) -> float:
    """Instant V(state) for one player, using the trained relative-to-best-opponent model."""
    features = extract_features(game, player_index)
    return model.predict(features)


if __name__ == "__main__":
    from skyjo import GreedyStrategy, RandomStrategy

    demo = Game([GreedyStrategy(), RandomStrategy(), GreedyStrategy()])
    demo.setup_round()
    for _ in range(6):
        if demo.is_round_over():
            break
        demo.step_turn()

    print("Mid-round board:")
    demo.render_text()

    for i, player in enumerate(demo.players):
        value = estimate_value(demo, player_index=i, n_samples=150)
        print(value)
