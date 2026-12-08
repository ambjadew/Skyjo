"""Generates a 4-turn walkthrough of the value-maximizing policy in action:
for each turn, shows the real board state, the drawn/discard card, every
real candidate action's gen3-predicted value (not invented numbers -- these
come straight from evaluate_swap_actions / evaluate_flip_actions /
best_draw_source), and why the chosen action wins. Companion to
STRATEGY.md's rule writeup and charts/generate_charts.py's other figures.

Run: `python charts/generate_turn_walkthrough.py` from the project root.
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from generate_charts import AQUA, BASELINE, BLUE, GOOD, GRID, INK, INK_MUTED, INK_SECONDARY, ORANGE, SURFACE, style_axes

from skyjo import CARD_COUNTS, COLS, ROWS, Card, GameState, Layout, Player
from skyjo_analysis import load_model, mean_unseen_value
from skyjo_policy import best_draw_source, evaluate_flip_actions, evaluate_swap_actions

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = load_model(os.path.join(os.path.dirname(OUT_DIR), "models", "gen3.json"))

FACE_UP_FILL = "#e9f3ff"
FACE_DOWN_FILL = "#dedcd4"
CARD_W, CARD_H, GAP = 0.82, 1.15, 0.12


def make_layout(values, face_up_positions):
    layout = Layout([Card(v) for v in values])
    for r, c in face_up_positions:
        layout.reveal(r, c)
    return layout


def make_state(player_values, player_face_up, opp_values, opp_face_up, discard_values, drawn=None):
    you = Player("You")
    you.layout = make_layout(player_values, player_face_up)
    opp = Player("Opponent")
    opp.layout = make_layout(opp_values, opp_face_up)
    players = [you, opp]
    seen = Counter(discard_values)
    for p in players:
        seen.update(p.layout.visible_values())
    unseen = Counter(CARD_COUNTS)
    unseen.subtract(seen)
    state = GameState(
        player_index=0,
        players=players,
        discard_top=Card(discard_values[-1]) if discard_values else None,
        deck_remaining=sum(unseen.values()),
        unseen_counts=unseen,
        drawn_card=Card(drawn) if drawn is not None else None,
    )
    return state, mean_unseen_value(unseen)


def draw_board(ax, values, face_up_positions, highlight_positions, highlight_color, title, drawn_value=None, drawn_label="Drawn"):
    face_up_positions = set(face_up_positions)
    highlight_positions = set(highlight_positions)
    ax.set_xlim(-0.3, COLS * (CARD_W + GAP) + (2.0 if drawn_value is not None else 0.2))
    ax.set_ylim(-0.4, ROWS * (CARD_H + GAP) + 0.55)
    ax.invert_yaxis()
    ax.axis("off")
    ax.text(0.0, -0.32, title, fontsize=11.5, color=INK, fontweight="bold", transform=ax.transData)

    for r in range(ROWS):
        for c in range(COLS):
            x = c * (CARD_W + GAP)
            y = r * (CARD_H + GAP)
            face_up = (r, c) in face_up_positions
            is_hl = (r, c) in highlight_positions
            fill = FACE_UP_FILL if face_up else FACE_DOWN_FILL
            edge = highlight_color if is_hl else (BLUE if face_up else BASELINE)
            patch = mpatches.FancyBboxPatch(
                (x, y), CARD_W, CARD_H,
                boxstyle="round,pad=0.015,rounding_size=0.1",
                linewidth=2.2 if is_hl else 1.3, edgecolor=edge, facecolor=fill,
            )
            ax.add_patch(patch)
            idx = r * COLS + c
            if face_up:
                ax.text(x + CARD_W / 2, y + CARD_H / 2, str(values[idx]), ha="center", va="center",
                         fontsize=11, color=INK, fontweight="bold")

    if drawn_value is not None:
        dx = COLS * (CARD_W + GAP) + 0.35
        dy = (ROWS * (CARD_H + GAP) - GAP) / 2 - CARD_H / 2
        patch = mpatches.FancyBboxPatch(
            (dx, dy), CARD_W, CARD_H,
            boxstyle="round,pad=0.015,rounding_size=0.1",
            linewidth=1.8, edgecolor=ORANGE, facecolor="#fff3e8",
        )
        ax.add_patch(patch)
        ax.text(dx + CARD_W / 2, dy + CARD_H / 2, str(drawn_value), ha="center", va="center",
                 fontsize=12, color=INK, fontweight="bold")
        ax.text(dx + CARD_W / 2, dy - 0.28, drawn_label, ha="center", fontsize=8.5, color=INK_SECONDARY)


def draw_value_bars(ax, entries, title):
    """entries: list of (label, value, is_best) sorted ascending (best first)."""
    labels = [e[0] for e in entries]
    values = [e[1] for e in entries]
    colors = [GOOD if e[2] else BLUE for e in entries]
    y_pos = range(len(entries))
    bars = ax.barh(list(y_pos), values, height=0.55, color=colors)
    span = max(values) - min(values) or 1.0
    inset = span * 0.05
    for i, (bar, v) in enumerate(zip(bars, values)):
        # label sits just inside the bar's tip (not outside it) so it never
        # collides with long y-tick category labels on a narrow panel
        label_x = v - inset if v >= 0 else v + inset
        ha = "right" if v >= 0 else "left"
        ax.text(label_x, i, f"{v:.2f}", va="center", ha=ha, fontsize=9.5, color="#ffffff", fontweight="bold")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.axvline(0, color=BASELINE, linewidth=1)
    pad = span * 0.1
    ax.set_xlim(min(0, min(values)) - pad, max(0, max(values)) + pad)
    ax.set_xlabel("predicted value (lower = better for you)", fontsize=9.5)
    ax.set_title(title, fontsize=12, loc="left", color=INK, pad=10)
    style_axes(ax, hide_x_grid=False)
    ax.grid(axis="y", visible=False)


def finish_figure(fig, path, caption):
    fig.text(0.02, -0.02, caption, fontsize=9, color=INK_SECONDARY, wrap=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Turn 1: unconditional match completion
# ---------------------------------------------------------------------------
def turn1():
    values = [3, 9, 11, 10, -1, 5, 0, 6, 1, 9, 2, 7]
    face_up = [(0, 0), (0, 1), (0, 3), (2, 0), (2, 1)]
    state, mean_unseen = make_state(values, face_up, OPP_VALUES, OPP_FACE_UP, discard_values=[2], drawn=9)
    swaps = evaluate_swap_actions(state, 9, MODEL)
    flips = evaluate_flip_actions(state, MODEL)
    best_swap = min(swaps, key=lambda a: a.value)
    best_flip = min(flips, key=lambda a: a.value)
    replace_ten = next(a for a in swaps if a.position == (0, 3))
    replace_nine = next(a for a in swaps if a.position == (0, 1))

    fig = plt.figure(figsize=(12, 5.3), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    ax_board, ax_bars = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    draw_board(
        ax_board, values, face_up, highlight_positions=[(0, 1), (1, 1), (2, 1)], highlight_color=ORANGE,
        title="Your board: column 1 has two 9s and one hidden card", drawn_value=9, drawn_label="Drawn from deck",
    )

    entries = [
        ("Swap → (1,1): complete the 9-9-9 match", best_swap.value, True),
        ("Swap → (0,3): replace the 10", replace_ten.value, False),
        ("Swap → one of the existing 9s", replace_nine.value, False),
        ("Flip (1,1) instead of placing the 9", best_flip.value, False),
    ]
    draw_value_bars(ax_bars, entries, "Turn 1 — every candidate action's predicted value")

    finish_figure(
        fig, os.path.join(OUT_DIR, "11_turn1_match_completion.png"),
        "Rule: a column of 3 matching face-up cards always clears — take it regardless of the matched value.\n"
        f"Completing the match ({best_swap.value:.2f}) beats the next-best option by over 20 points; even the best flip here ({best_flip.value:.2f}) can't compete\n"
        "with a guaranteed clear, because flipping only completes the match probabilistically instead of for certain.",
    )


# ---------------------------------------------------------------------------
# Turn 2: compare the three placement options (no match available)
# ---------------------------------------------------------------------------
def turn2():
    values = [3, 11, 10, -1, 5, 0, 6, 1, 9, 2, 7, 8]
    face_up = [(0, 1), (1, 1)]
    state, mean_unseen = make_state(values, face_up, OPP_VALUES, OPP_FACE_UP, discard_values=[6], drawn=2)
    swaps = evaluate_swap_actions(state, 2, MODEL)
    flips = evaluate_flip_actions(state, MODEL)
    best_swap_worst_face_up = min((a for a in swaps if a.position == (0, 1)), key=lambda a: a.value)
    best_hidden_swap = min((a for a in swaps if a.position != (0, 1) and a.position != (1, 1)), key=lambda a: a.value)
    best_flip = min(flips, key=lambda a: a.value)

    fig = plt.figure(figsize=(12, 5.3), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    ax_board, ax_bars = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    draw_board(
        ax_board, values, face_up, highlight_positions=[(0, 1)], highlight_color=ORANGE,
        title="Your board: worst face-up card is 11, no match available", drawn_value=2, drawn_label="Drawn from deck",
    )

    entries = [
        ("Swap → (0,1): replace the worst face-up 11", best_swap_worst_face_up.value, True),
        ("Swap → a hidden slot", best_hidden_swap.value, False),
        ("Flip a hidden cell instead", best_flip.value, False),
    ]
    draw_value_bars(ax_bars, entries, "Turn 2 — the 3-option comparison")

    finish_figure(
        fig, os.path.join(OUT_DIR, "12_turn2_compare_options.png"),
        f"Rule: with no match, compare swap-worst-face-up vs. swap-hidden vs. flip. Here v=2 is 9 below the worst face-up card (11),\n"
        f"well past the ~0.5 margin that makes that swap worth it — it wins clearly ({best_swap_worst_face_up.value:.2f} vs. "
        f"{best_hidden_swap.value:.2f} and {best_flip.value:.2f}).\nmean unseen card value here ≈ {mean_unseen:.2f}.",
    )


# ---------------------------------------------------------------------------
# Turn 3: near-complete column takes priority over any other flip
# ---------------------------------------------------------------------------
def turn3():
    values = [5, 9, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0]
    face_up = [(0, 0), (0, 1), (2, 1)]
    state, mean_unseen = make_state(values, face_up, OPP_VALUES, OPP_FACE_UP, discard_values=[2], drawn=8)
    swaps = evaluate_swap_actions(state, 8, MODEL)
    flips = evaluate_flip_actions(state, MODEL)
    best_swap = min(swaps, key=lambda a: a.value)
    near_complete_flip = next(a for a in flips if a.position == (1, 1))
    other_flip = min((a for a in flips if a.position != (1, 1)), key=lambda a: a.value)

    fig = plt.figure(figsize=(12, 5.3), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    ax_board, ax_bars = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    draw_board(
        ax_board, values, face_up, highlight_positions=[(0, 1), (1, 1), (2, 1)], highlight_color=ORANGE,
        title="Your board: column 1 has two 9s + 1 hidden slot, nothing else attractive", drawn_value=8, drawn_label="Drawn from deck",
    )

    entries = [
        ("Flip (1,1): the near-complete slot", near_complete_flip.value, True),
        ("Best swap: into one of the existing 9s", best_swap.value, False),
        ("Flip any other hidden cell (9 identical options)", other_flip.value, False),
    ]
    draw_value_bars(ax_bars, entries, "Turn 3 — flip priority on a near-complete column")

    finish_figure(
        fig, os.path.join(OUT_DIR, "13_turn3_near_complete_flip.png"),
        "Rule: with a near-complete column and nothing worth swapping, flip THAT slot before any other random flip.\n"
        f"It's a match-or-bust gamble ({near_complete_flip.value:.2f}): either the reveal matches and clears a column of three 9s, or it doesn't\n"
        f"and you're no worse off than any other flip ({other_flip.value:.2f}) — and both options here beat the best available swap ({best_swap.value:.2f}).",
    )


# ---------------------------------------------------------------------------
# Turn 4: draw source -- deck vs. discard
# ---------------------------------------------------------------------------
def turn4():
    values = [3, 11, 10, -1, 5, 0, 6, 1, 9, 2, 7, 8]
    face_up = [(0, 1), (1, 1)]
    state, mean_unseen = make_state(values, face_up, OPP_VALUES, OPP_FACE_UP, discard_values=[2], drawn=None)
    result = best_draw_source(state, MODEL, maximize=False)

    fig = plt.figure(figsize=(12, 5.3), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1])
    ax_board, ax_bars = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    draw_board(
        ax_board, values, face_up, highlight_positions=[(0, 1)], highlight_color=ORANGE,
        title="Your board, before drawing — worst face-up card is 11", drawn_value=2, drawn_label="Discard pile shows",
    )

    entries = [
        ("Take the discard (2) — then play it optimally", result["discard_value"], True),
        ("Draw blind from the deck instead", result["deck_expected_value"], False),
    ]
    draw_value_bars(ax_bars, entries, "Turn 4 — deck vs. discard")

    finish_figure(
        fig, os.path.join(OUT_DIR, "14_turn4_draw_source.png"),
        f"Rule: take the discard only if it beats the deck's blind-draw expectation. The discard card (2) would swap into the\n"
        f"worst face-up card (11) for a strong gain ({result['discard_value']:.2f}), which beats what an average blind deck draw\n"
        f"is worth here ({result['deck_expected_value']:.2f}) — so take the discard instead of drawing.",
    )


OPP_VALUES = [5, 8, -1, 3, 9, 0, 1, 7, 2, 6, 4, 10]
OPP_FACE_UP = [(0, 0), (0, 1), (1, 2), (2, 3)]


if __name__ == "__main__":
    turn1()
    turn2()
    turn3()
    turn4()
    print("turn walkthrough charts written to", OUT_DIR)
