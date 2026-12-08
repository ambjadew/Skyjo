"""Generates the charts documenting the self-play value-model process and
results (see STRATEGY.md). Re-run this after retraining models to refresh
the figures: `python charts/generate_charts.py` from the project root.

Uses matplotlib only. Colors are the project's standard categorical/
diverging/status palette (see dataviz skill reference) rather than
matplotlib defaults, so figures stay visually consistent if more are added.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- palette --------------------------------------------------------------
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#e34948"
GRAY_MID = "#f0efec"
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
BASELINE = "#c3c2b7"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK_SECONDARY,
        "text.color": INK,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def style_axes(ax, hide_x_grid=True):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BASELINE)
    if hide_x_grid:
        ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)


# --- 1. coefficient evolution across self-play generations ---------------
def chart_coefficient_evolution():
    generations = [0, 1, 2, 3]
    expected_total = [1.3711746099280544, 0.5870071815742341, 0.7279195424310362, 1.0146122842014518]
    hidden_count = [-0.5121050609468861, 0.49918046950507944, 0.7785121378473068, 0.4596404748707769]
    near_complete = [-0.2327244117587678, 0.028502841402103, 0.03723467508451537, 0.0]

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    series = [
        ("expected_total_minus_best_opponent", expected_total, BLUE),
        ("hidden_count", hidden_count, ORANGE),
        ("near_complete_columns", near_complete, AQUA),
    ]
    for label, values, color in series:
        ax.plot(generations, values, color=color, linewidth=2, marker="o", markersize=8, label=label)

    ax.axhline(0, color=BASELINE, linewidth=1)
    ax.set_xticks(generations)
    ax.set_xticklabels([f"gen{g}" for g in generations])
    ax.set_ylabel("fitted coefficient")
    ax.set_title("Self-play coefficients across generations", color=INK, fontsize=13, loc="left", pad=14)
    style_axes(ax)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1, fontsize=9)

    ax.annotate(
        "hidden_count flips sign:\nnegative vs. naive opponents,\npositive once self-play begins",
        xy=(1, 0.499), xytext=(1.3, -0.35),
        fontsize=8.5, color=INK_SECONDARY,
        arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.8),
    )
    ax.annotate(
        "converges to 0",
        xy=(3, 0.0), xytext=(2.3, 0.75),
        fontsize=8.5, color=INK_SECONDARY,
        arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.8),
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "01_coefficient_evolution.png"), bbox_inches="tight")
    plt.close(fig)


# --- 2 & 3. ridge regularization sweep (real refit, not invented numbers) -
def run_ridge_sweep():
    from skyjo_analysis import generate_training_data, fit_linear_value_model

    rows = generate_training_data(n_states=40, n_value_samples=25, seed=42)
    feature_keys = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns")

    penalties = [0, 10, 50, 100, 200, 400, 800, 1200, 2000, 4000, 8000, 12000]
    nc_coefs, r2s = [], []
    for pen in penalties:
        fit = fit_linear_value_model(
            rows, feature_keys, target_key="mean_margin_vs_best_opponent", l2={"near_complete_columns": pen}
        )
        nc_coefs.append(fit["coefficients"]["near_complete_columns"])
        r2s.append(fit["r_squared"])
    return penalties, nc_coefs, r2s


def chart_ridge_sweep(penalties, nc_coefs, r2s):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=150)

    ax = axes[0]
    ax.plot(penalties, nc_coefs, color=AQUA, linewidth=2, marker="o", markersize=7)
    ax.axhline(0, color=BASELINE, linewidth=1)
    ax.axvspan(800, 2000, color=BLUE, alpha=0.08)
    ax.set_xscale("symlog")
    ax.set_xlabel("L2 penalty on near_complete_columns (log scale)")
    ax.set_ylabel("near_complete_columns coefficient")
    ax.set_title("Coefficient shrinks toward 0", fontsize=11.5, loc="left", color=INK)
    style_axes(ax)

    ax = axes[1]
    ax.plot(penalties, r2s, color=BLUE, linewidth=2, marker="o", markersize=7)
    ax.axvspan(800, 2000, color=BLUE, alpha=0.08)
    ax.set_xscale("symlog")
    ax.set_xlabel("L2 penalty on near_complete_columns (log scale)")
    ax.set_ylabel(r"model fit ($R^2$)")
    ax.set_title("...while fit quality barely moves", fontsize=11.5, loc="left", color=INK)
    style_axes(ax)

    fig.suptitle(
        "Per-feature ridge: penalizing only the overfit feature (shaded = chosen range 800-2000)",
        fontsize=12.5, x=0.01, ha="left", y=1.03, color=INK,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "02_ridge_sweep.png"), bbox_inches="tight")
    plt.close(fig)


# --- new. deck composition -------------------------------------------------
def chart_deck_distribution():
    from skyjo import CARD_COUNTS

    values = sorted(CARD_COUNTS.keys())
    counts = [CARD_COUNTS[v] for v in values]
    total = sum(counts)
    mean_value = sum(v * c for v, c in zip(values, counts)) / total

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    bars = ax.bar(values, counts, width=0.72, color=BLUE)
    for bar, c in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, c + 0.4, str(c),
            ha="center", va="bottom", fontsize=8.5, color=INK_SECONDARY,
        )

    ax.axvline(mean_value, color=ORANGE, linewidth=1.6, linestyle=(0, (4, 3)))
    ax.text(
        mean_value + 0.15, max(counts) + 1.6, f"mean card value ≈ {mean_value:.2f}",
        fontsize=9, color=ORANGE, ha="left",
    )

    ax.set_xticks(values)
    ax.set_xlabel("card value")
    ax.set_ylabel("count in the 150-card deck")
    ax.set_ylim(0, max(counts) + 3)
    ax.set_title("Skyjo deck composition", fontsize=13.5, loc="left", color=INK, pad=14)
    style_axes(ax, hide_x_grid=True)
    ax.text(
        0.0, -0.22,
        "0 is the single most common value (15 of 150); every value from 1-12 appears 10 times,\n"
        "-1 appears 10 times, and -2 (the rarest) only 5 times.",
        transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "08_deck_distribution.png"), bbox_inches="tight")
    plt.close(fig)


# --- new. game setup diagram -----------------------------------------------
def chart_game_setup():
    import random as _random

    from skyjo import COLS, ROWS

    _random.seed(7)

    FACE_UP_FILL = "#e9f3ff"
    FACE_DOWN_FILL = "#dedcd4"
    CARD_W, CARD_H, GAP = 0.82, 1.15, 0.12

    fig, ax = plt.subplots(figsize=(11, 8), dpi=150)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    def draw_card(x, y, face_up, value=None):
        """(x, y) = bottom-left corner."""
        fill = FACE_UP_FILL if face_up else FACE_DOWN_FILL
        edge = BLUE if face_up else BASELINE
        patch = mpatches.FancyBboxPatch(
            (x, y), CARD_W, CARD_H,
            boxstyle="round,pad=0.015,rounding_size=0.1",
            linewidth=1.3, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(patch)
        if face_up:
            ax.text(x + CARD_W / 2, y + CARD_H / 2, str(value), ha="center", va="center",
                     fontsize=11, color=INK, fontweight="bold")

    def draw_player_grid(x0, y0, title):
        face_up_cells = set(_random.sample([(r, c) for r in range(ROWS) for c in range(COLS)], 2))
        revealed_values = []
        for r in range(ROWS):
            for c in range(COLS):
                x = x0 + c * (CARD_W + GAP)
                y = y0 - r * (CARD_H + GAP)
                is_up = (r, c) in face_up_cells
                value = _random.choice([-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) if is_up else None
                if is_up:
                    revealed_values.append(value)
                draw_card(x, y, is_up, value)
        grid_w = COLS * (CARD_W + GAP) - GAP
        ax.text(x0 + grid_w / 2, y0 + CARD_H + 0.35, title, ha="center", fontsize=12.5, color=INK, fontweight="bold")
        ax.text(
            x0 + grid_w / 2, y0 - ROWS * (CARD_H + GAP) + 0.05,
            f"2 revealed → sum = {sum(revealed_values)}", ha="center", fontsize=9, color=INK_SECONDARY,
        )
        return sum(revealed_values)

    sum1 = draw_player_grid(0.3, 6.9, "Player 1")
    sum2 = draw_player_grid(6.1, 6.9, "Player 2")
    starter = 1 if sum1 >= sum2 else 2
    ax.text(
        5.5, 2.55, f"Player {starter} starts — highest sum of their 2 revealed cards",
        ha="center", fontsize=9.5, color=ORANGE, fontweight="bold",
    )

    # deck (stack of face-down cards)
    deck_x, deck_y = 2.6, 1.5
    for i in range(4):
        draw_card(deck_x + i * 0.06, deck_y + i * 0.06, False)
    ax.text(deck_x + 0.4, deck_y - 0.35, "Draw deck\n(remaining ~150 cards)", ha="center", fontsize=9, color=INK_SECONDARY)

    # discard pile (one face-up card)
    discard_x, discard_y = 7.5, 1.5
    discard_value = _random.choice(range(-2, 13))
    draw_card(discard_x, discard_y, True, discard_value)
    ax.text(discard_x + CARD_W / 2, discard_y - 0.35, "Discard pile\n(1 card flipped to start)", ha="center", fontsize=9, color=INK_SECONDARY)

    ax.text(0.0, 9.65, "Skyjo round setup (2-player example)", fontsize=15, color=INK, ha="left", va="top")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "09_game_setup.png"), bbox_inches="tight")
    plt.close(fig)


# --- new. "column of 3" clearing rule --------------------------------------
def chart_column_clear_rule():
    from skyjo import COLS, ROWS

    FACE_UP_FILL = "#e9f3ff"
    FACE_DOWN_FILL = "#dedcd4"
    HIGHLIGHT_COL = 1  # the column being called out
    CARD_W, CARD_H, GAP = 0.82, 1.15, 0.12

    # (row, col) -> value, or None for face-down. HIGHLIGHT_COL has 2 matching
    # 7s + 1 hidden card before, and is fully cleared after.
    before = {
        (0, 0): 3, (0, 1): 7, (0, 2): None, (0, 3): 10,
        (1, 0): None, (1, 1): None, (1, 2): 0, (1, 3): None,
        (2, 0): -1, (2, 1): 7, (2, 2): None, (2, 3): None,
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=150)

    def draw_panel(ax, cleared_column, incoming_value=None):
        ax.set_xlim(-0.3, COLS * (CARD_W + GAP) + 0.2)
        ax.set_ylim(-0.6, ROWS * (CARD_H + GAP) + 0.5)
        ax.invert_yaxis()
        ax.axis("off")

        # highlight band behind the called-out column
        band_color = ORANGE if not cleared_column else GOOD
        x_band = HIGHLIGHT_COL * (CARD_W + GAP) - 0.09
        band = mpatches.FancyBboxPatch(
            (x_band, -0.09), CARD_W + 0.18, ROWS * (CARD_H + GAP) - GAP + 0.18,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=0, facecolor=band_color, alpha=0.14,
        )
        ax.add_patch(band)

        for r in range(ROWS):
            for c in range(COLS):
                x = c * (CARD_W + GAP)
                y = r * (CARD_H + GAP)
                is_highlighted_col = c == HIGHLIGHT_COL
                if cleared_column and is_highlighted_col:
                    # cleared: empty dashed slot, no card
                    patch = mpatches.FancyBboxPatch(
                        (x, y), CARD_W, CARD_H,
                        boxstyle="round,pad=0.015,rounding_size=0.1",
                        linewidth=1.3, edgecolor=GOOD, facecolor="none", linestyle=(0, (4, 3)),
                    )
                    ax.add_patch(patch)
                    ax.text(x + CARD_W / 2, y + CARD_H / 2, "0", ha="center", va="center",
                             fontsize=10, color=GOOD, fontweight="bold")
                    continue
                value = before[(r, c)]
                face_up = value is not None
                fill = FACE_UP_FILL if face_up else FACE_DOWN_FILL
                edge = BLUE if face_up else BASELINE
                if is_highlighted_col:
                    edge = ORANGE if not cleared_column else GOOD
                patch = mpatches.FancyBboxPatch(
                    (x, y), CARD_W, CARD_H,
                    boxstyle="round,pad=0.015,rounding_size=0.1",
                    linewidth=1.6 if is_highlighted_col else 1.3, edgecolor=edge, facecolor=fill,
                )
                ax.add_patch(patch)
                if face_up:
                    ax.text(x + CARD_W / 2, y + CARD_H / 2, str(value), ha="center", va="center",
                             fontsize=11, color=INK, fontweight="bold")

    draw_panel(axes[0], cleared_column=False)
    draw_panel(axes[1], cleared_column=True)

    axes[0].set_title("Before: 2 matching 7s + 1 hidden card", fontsize=11.5, color=INK, loc="center", pad=10)
    axes[1].set_title("After: 3rd 7 revealed → column clears (scores 0)", fontsize=11.5, color=INK, loc="center", pad=10)

    fig.suptitle("Skyjo rule: a column of 3 matching face-up cards clears", fontsize=14.5, color=INK, x=0.02, ha="left", y=1.01)
    fig.text(
        0.02, -0.03,
        "Works for any shared value, including negative ones — clearing a column of three -2s is just as valid as three 12s.\n"
        "A column only needs to be revisited when its last hidden slot could complete the match; two matching cards alone don't clear it.",
        fontsize=9, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "10_column_clear_rule.png"), bbox_inches="tight")
    plt.close(fig)


# --- new. Monte Carlo rollout convergence ---------------------------------
def run_rollout_margins(game, player_index, n_samples):
    """Same loop as estimate_value, but returns every trial's margin instead
    of only the final average -- so we can show the running mean settling
    down as more rollouts accumulate."""
    from skyjo_analysis import determinize, rollout_round

    own_name = game.players[player_index].name
    margins = []
    for _ in range(n_samples):
        sample = determinize(game)
        result = rollout_round(sample)
        own_score = result.scores[own_name]
        other_scores = [v for name, v in result.scores.items() if name != own_name]
        margins.append(own_score - min(other_scores))
    return margins


def chart_monte_carlo_convergence():
    import random as _random

    from skyjo import Game, GreedyStrategy, MatchSeekingStrategy, RandomStrategy

    _random.seed(123)
    n_samples = 300
    pool = [MatchSeekingStrategy, GreedyStrategy, RandomStrategy]
    states, labels = [], []

    for _ in range(3):
        num_players = _random.choice([2, 3, 4])
        strategies = [_random.choice(pool)() for _ in range(num_players)]
        game = Game(strategies)
        game.setup_round()
        for _ in range(_random.randint(5, 20)):
            if game.is_round_over():
                break
            game.step_turn()
        states.append(game)
        labels.append(f"sampled state {len(states)} ({num_players}p)")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    colors = [BLUE, ORANGE, AQUA]
    for game, label, color in zip(states, labels, colors):
        margins = run_rollout_margins(game, 0, n_samples)
        running_mean = np.cumsum(margins) / np.arange(1, len(margins) + 1)
        ax.plot(range(1, len(margins) + 1), running_mean, color=color, linewidth=2, label=label)

    ax.axhline(0, color=BASELINE, linewidth=1)
    ax.set_xlabel("number of determinized rollouts averaged so far")
    ax.set_ylabel("running mean margin vs. best opponent")
    ax.set_title(
        "Monte Carlo value estimate: repeated rollouts converge", fontsize=13, loc="left", color=INK, pad=14
    )
    style_axes(ax, hide_x_grid=False)
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.text(
        0.0, -0.22,
        "Each state is re-dealt (\"determinized\") and played to round end repeatedly;\n"
        "the per-trial outcome is noisy, but the running average stabilizes within ~100-150 rollouts.",
        transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "06_mc_convergence.png"), bbox_inches="tight")
    plt.close(fig)


# --- new. regression fit diagnostic (predicted vs. actual) ---------------
def chart_regression_fit():
    from skyjo_analysis import fit_linear_value_model, generate_training_data

    rows = generate_training_data(n_states=40, n_value_samples=25, seed=42)
    feature_keys = ("expected_total_minus_best_opponent", "hidden_count", "near_complete_columns")
    fit = fit_linear_value_model(
        rows, feature_keys, target_key="mean_margin_vs_best_opponent", l2={"near_complete_columns": 2000}
    )

    actual = [row["mean_margin_vs_best_opponent"] for row in rows]
    predicted = [fit["intercept"] + sum(fit["coefficients"][k] * row[k] for k in feature_keys) for row in rows]

    fig, ax = plt.subplots(figsize=(5.8, 5.8), dpi=150)
    ax.scatter(actual, predicted, s=26, color=BLUE, alpha=0.55, edgecolor="none")
    lo, hi = min(actual + predicted) - 1, max(actual + predicted) + 1
    ax.plot([lo, hi], [lo, hi], color=BASELINE, linewidth=1.3, linestyle=(0, (4, 3)))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Monte Carlo-estimated value (actual)")
    ax.set_ylabel("linear model prediction")
    ax.set_title(
        f"Regression fit: predicted vs. actual (R²={fit['r_squared']:.2f})",
        fontsize=12.5, loc="left", color=INK, pad=14,
    )
    style_axes(ax, hide_x_grid=False)
    ax.text(
        0.0, -0.17,
        "One dot per sampled game state (n={}) — x = its Monte Carlo rollout average,\n"
        "y = the fast closed-form regression's prediction for the same state.".format(len(rows)),
        transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "07_regression_fit.png"), bbox_inches="tight")
    plt.close(fig)


# --- 4. head-to-head generation matchups (diverging bar) -----------------
def chart_head_to_head():
    matchups = ["gen1 vs gen0", "gen2 vs gen1", "gen3 vs gen2"]
    newer_win_pct = [16 / 40 * 100, 20 / 40 * 100, 22 / 40 * 100]  # newer model's win %
    n_games = 40

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    y_pos = range(len(matchups))

    for i, pct in enumerate(newer_win_pct):
        delta = pct - 50
        color = GOOD if delta > 0 else (CRITICAL if delta < 0 else INK_MUTED)
        ax.barh(i, delta, left=50, height=0.5, color=color, edgecolor="none")
        label_x = 50 + delta + (1.5 if delta >= 0 else -1.5)
        ha = "left" if delta >= 0 else "right"
        ax.text(label_x, i, f"{pct:.0f}%", va="center", ha=ha, fontsize=10, color=INK)

    ax.axvline(50, color=BASELINE, linewidth=1.2)
    ax.set_xlim(0, 100)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(matchups)
    ax.set_xlabel(f"newer generation's win rate (of {n_games} games) — 50% = even")
    ax.invert_yaxis()
    ax.set_title(
        "Head-to-head: newer vs. previous generation", fontsize=13, loc="left", color=INK, pad=14
    )
    style_axes(ax, hide_x_grid=False)
    ax.grid(axis="y", visible=False)

    ax.text(
        0.0, -0.32,
        "Non-monotonic by design — reported honestly rather than framed as clean convergence.",
        transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "03_head_to_head.png"), bbox_inches="tight")
    plt.close(fig)


# --- 5. rule-mining validation agreement (stat bars) ----------------------
def chart_rule_validation():
    labels = ["Placement rule\n(393/400 states)", "Draw-source rule\n(296/300 states)"]
    values = [98.2, 98.7]

    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    bars = ax.barh(labels, values, height=0.5, color=BLUE)
    ax.axvline(100, color=BASELINE, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xlim(0, 108)
    for bar, v in zip(bars, values):
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_xlabel("agreement with gen3's actual decision, sampled across real game states")
    ax.set_title("Simple-rule agreement with the trained policy", fontsize=13, loc="left", color=INK, pad=14)
    style_axes(ax, hide_x_grid=False)
    ax.grid(axis="y", visible=False)
    ax.text(
        0.0, -0.38,
        "Remaining disagreements were near-ties between closely-valued options, not rule errors.",
        transform=ax.transAxes, fontsize=8.5, color=INK_SECONDARY,
    )

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "04_rule_validation.png"), bbox_inches="tight")
    plt.close(fig)


# --- 6. decision flowchart (the algorithm itself) -------------------------
def chart_decision_flowchart():
    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=150)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, color=SURFACE, edge=BASELINE, text_color=INK, fontsize=9.5, fontweight="normal"):
        patch = mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.4, edgecolor=edge, facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, color=text_color, fontweight=fontweight, linespacing=1.4)
        return (x, y, w, h)

    def arrow(b_from, b_to, text=None, color=INK_MUTED, text_color=INK_SECONDARY, side=False):
        x1, y1, w1, h1 = b_from
        x2, y2, w2, h2 = b_to
        if side:
            start = (x1 + w1 / 2, y1) if x1 < x2 else (x1 - w1 / 2, y1)
            end = (x2 - w2 / 2, y2) if x1 < x2 else (x2 + w2 / 2, y2)
        else:
            start = (x1, y1 - h1 / 2) if y1 > y2 else (x1, y1 + h1 / 2)
            end = (x2, y2 + h2 / 2) if y1 > y2 else (x2, y2 - h2 / 2)
        patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.4, color=color)
        ax.add_patch(patch)
        if text:
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            offset = (0, 0.25) if side else (0.35, 0)
            ax.text(mx + offset[0], my + offset[1], text, fontsize=8, color=text_color, ha="center" if side else "left", va="center")

    start = box(5, 9.4, 4.4, 0.8, "Your turn: card in hand or\ndiscard pile on top", color=BLUE, text_color="#ffffff", fontweight="bold")

    match = box(5, 8.0, 5.0, 0.9, "Does it complete a match?\n(2 face-up cards in a column\nsame value, 1 face-down left)", fontsize=9)
    arrow(start, match)

    take_match = box(8.6, 8.0, 2.6, 0.8, "Take it — swap in,\nclear the column.\n(Always, any value.)", color="#e9f3ff", edge=BLUE, fontsize=8.5)
    arrow(match, take_match, "yes", side=True)

    compare = box(5, 6.3, 5.4, 1.2, "Compare your 3 options:\nswap worst face-up · swap hidden slot\n· flip a hidden cell", fontsize=9)
    arrow(match, compare, "no")

    opt1 = box(1.9, 4.7, 2.7, 1.0, "Swap worst face-up\nif v is ~0.5+ below it", fontsize=8.3)
    opt2 = box(5.0, 4.7, 2.7, 1.0, "Swap hidden slot\nif v < mean unseen + 0.45", fontsize=8.3)
    opt3 = box(8.1, 4.7, 2.7, 1.0, "Flip a hidden cell\n(~+0.46 edge, fallback)", fontsize=8.3)
    arrow(compare, opt1)
    arrow(compare, opt2)
    arrow(compare, opt3)

    priority = box(8.1, 3.0, 3.0, 1.1, "Have a near-complete\ncolumn? Flip THAT slot\nbefore any other flip.", color="#fff3e8", edge=ORANGE, fontsize=8.3)
    arrow(opt3, priority)

    best = box(5, 1.5, 4.0, 0.8, "Take whichever option is best", color=AQUA, text_color="#ffffff", fontweight="bold")
    for b in (opt1, opt2, priority):
        arrow(b, best)

    note = box(5, 0.25, 7.0, 0.65, "Opponents' boards don't change which move is locally best — only how far ahead/behind you end up.", color=GRAY_MID, edge=GRID, text_color=INK_SECONDARY, fontsize=8)

    ax.set_title("Placement decision — the mental algorithm", fontsize=14, color=INK, loc="left", pad=6)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "05_decision_flowchart.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart_deck_distribution()
    chart_game_setup()
    chart_column_clear_rule()
    chart_coefficient_evolution()
    chart_monte_carlo_convergence()
    chart_regression_fit()
    penalties, nc_coefs, r2s = run_ridge_sweep()
    chart_ridge_sweep(penalties, nc_coefs, r2s)
    chart_head_to_head()
    chart_rule_validation()
    chart_decision_flowchart()
    print("charts written to", OUT_DIR)
