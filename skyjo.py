"""
Skyjo game engine.

Importable simulation of the card game Skyjo for 2-4 players, built so
strategies can be swapped in programmatically and full game state can be
inspected at any point (card counting, board visualization) for game
theoretic analysis.

Typical usage:

    from skyjo import Game, RandomStrategy, GreedyStrategy

    game = Game([RandomStrategy(), GreedyStrategy(), GreedyStrategy()])
    result = game.play_game()
    game.render_text()
    game.plot_board()
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional

ROWS = 3
COLS = 4
CARDS_PER_LAYOUT = ROWS * COLS

# value -> count in the 150-card deck
CARD_COUNTS = {
    -2: 5,
    -1: 10,
    0: 15,
    **{v: 10 for v in range(1, 13)},
}

FINISHER_PENALTY_MULTIPLIER = 2
DEFAULT_SCORE_LIMIT = 100


class DrawSource(Enum):
    DECK = "deck"
    DISCARD = "discard"


class ActionType(Enum):
    SWAP = "swap"
    DISCARD_AND_FLIP = "discard_and_flip"


@dataclass(frozen=True)
class Card:
    value: int

    def __repr__(self) -> str:
        return str(self.value)


def build_deck() -> list[Card]:
    return [Card(v) for v, n in CARD_COUNTS.items() for _ in range(n)]


@dataclass
class Cell:
    card: Optional[Card]
    face_up: bool = False
    cleared: bool = False


class Layout:
    """A player's 3x4 grid of cards."""

    def __init__(self, cards: list[Card]):
        if len(cards) != CARDS_PER_LAYOUT:
            raise ValueError(f"Layout needs {CARDS_PER_LAYOUT} cards, got {len(cards)}")
        self.grid: list[list[Cell]] = [
            [Cell(cards[r * COLS + c]) for c in range(COLS)] for r in range(ROWS)
        ]

    def cell(self, row: int, col: int) -> Cell:
        return self.grid[row][col]

    def all_cells(self) -> list[Cell]:
        return [cell for row in self.grid for cell in row]

    def is_fully_revealed(self) -> bool:
        return all(cell.cleared or cell.face_up for cell in self.all_cells())

    def face_down_positions(self) -> list[tuple[int, int]]:
        return [
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if not self.grid[r][c].cleared and not self.grid[r][c].face_up
        ]

    def reveal(self, row: int, col: int) -> Card:
        cell = self.grid[row][col]
        cell.face_up = True
        return cell.card

    def replace(self, row: int, col: int, new_card: Card) -> Card:
        cell = self.grid[row][col]
        old_card = cell.card
        cell.card = new_card
        cell.face_up = True
        return old_card

    def check_and_clear_columns(self) -> list[Card]:
        """Clear any column of 3 face-up cards sharing one value. Returns cleared cards."""
        cleared: list[Card] = []
        for c in range(COLS):
            column = [self.grid[r][c] for r in range(ROWS)]
            if all(cell.face_up and not cell.cleared for cell in column):
                values = {cell.card.value for cell in column}
                if len(values) == 1:
                    for cell in column:
                        cleared.append(cell.card)
                        cell.cleared = True
                        cell.card = None
        return cleared

    def score(self) -> int:
        return sum(cell.card.value for cell in self.all_cells() if not cell.cleared and cell.card is not None)

    def visible_values(self) -> list[int]:
        return [cell.card.value for cell in self.all_cells() if cell.face_up and not cell.cleared]

    def render_text(self) -> str:
        lines = []
        for r in range(ROWS):
            row_strs = []
            for c in range(COLS):
                cell = self.grid[r][c]
                if cell.cleared:
                    row_strs.append("  . ")
                elif cell.face_up:
                    row_strs.append(f"{cell.card.value:>3} ")
                else:
                    row_strs.append("  ? ")
            lines.append("".join(row_strs))
        return "\n".join(lines)


class Deck:
    def __init__(self):
        self._cards = build_deck()
        random.shuffle(self._cards)

    def __len__(self) -> int:
        return len(self._cards)

    def draw(self) -> Card:
        return self._cards.pop()

    def refill_from(self, cards: list[Card]) -> None:
        self._cards = list(cards)
        random.shuffle(self._cards)

    def remaining_cards(self) -> list[Card]:
        return list(self._cards)

    def set_order(self, cards: list[Card]) -> None:
        self._cards = list(cards)


class DiscardPile:
    def __init__(self):
        self._cards: list[Card] = []

    def __len__(self) -> int:
        return len(self._cards)

    def top(self) -> Optional[Card]:
        return self._cards[-1] if self._cards else None

    def add(self, card: Card) -> None:
        self._cards.append(card)

    def take_top(self) -> Card:
        return self._cards.pop()

    def take_rest_for_reshuffle(self) -> list[Card]:
        """Empty the deck's discard down to its top card (used when the deck runs out)."""
        if not self._cards:
            return []
        keep_top = self._cards[-1]
        rest = self._cards[:-1]
        self._cards = [keep_top]
        return rest

    def all_cards(self) -> list[Card]:
        return list(self._cards)


class CardCounter:
    """Running tally of where every card value currently is."""

    def __init__(self):
        self.total = Counter(CARD_COUNTS)

    def unseen(self, deck: Deck, discard: DiscardPile, players: list["Player"]) -> Counter:
        """Cards whose value isn't publicly known: in the deck or face-down in any layout."""
        seen = Counter(c.value for c in discard.all_cards())
        for p in players:
            seen.update(p.layout.visible_values())
        remaining = Counter(self.total)
        remaining.subtract(seen)
        return remaining

    def in_discard(self, discard: DiscardPile) -> Counter:
        return Counter(c.value for c in discard.all_cards())

    def visible_in_layouts(self, players: list["Player"]) -> dict[str, Counter]:
        return {p.name: Counter(p.layout.visible_values()) for p in players}


@dataclass
class GameState:
    """Snapshot handed to a strategy when it must decide something."""

    player_index: int
    players: list["Player"]
    discard_top: Optional[Card]
    deck_remaining: int
    unseen_counts: Counter
    drawn_card: Optional[Card] = None


class Strategy:
    """Base class: override to plug in a decision policy for analysis."""

    def choose_draw_source(self, state: GameState) -> DrawSource:
        return DrawSource.DECK

    def choose_action(self, state: GameState) -> ActionType:
        return ActionType.SWAP

    def choose_swap_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        face_down = layout.face_down_positions()
        if face_down:
            return face_down[0]
        return (0, 0)

    def choose_flip_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        face_down = layout.face_down_positions()
        return face_down[0] if face_down else (0, 0)

    def choose_initial_flips(self, layout: Layout) -> list[tuple[int, int]]:
        positions = [(r, c) for r in range(ROWS) for c in range(COLS)]
        return random.sample(positions, 2)


class RandomStrategy(Strategy):
    def choose_draw_source(self, state: GameState) -> DrawSource:
        if state.discard_top is not None and random.random() < 0.5:
            return DrawSource.DISCARD
        return DrawSource.DECK

    def choose_action(self, state: GameState) -> ActionType:
        layout = state.players[state.player_index].layout
        if not layout.face_down_positions():
            return ActionType.SWAP
        return random.choice(list(ActionType))

    def choose_swap_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        positions = [
            (r, c)
            for r in range(ROWS)
            for c in range(COLS)
            if not layout.grid[r][c].cleared
        ]
        return random.choice(positions)

    def choose_flip_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        face_down = layout.face_down_positions()
        return random.choice(face_down) if face_down else (0, 0)


class GreedyStrategy(Strategy):
    """Simple heuristic: take the discard if it's good, swap out the worst known card."""

    GOOD_DISCARD_THRESHOLD = 3

    def choose_draw_source(self, state: GameState) -> DrawSource:
        if state.discard_top is not None and state.discard_top.value <= self.GOOD_DISCARD_THRESHOLD:
            return DrawSource.DISCARD
        return DrawSource.DECK

    def _worst_face_up(self, layout: Layout) -> Optional[tuple[int, int]]:
        best = None
        best_value = -999
        for r in range(ROWS):
            for c in range(COLS):
                cell = layout.grid[r][c]
                if cell.face_up and not cell.cleared and cell.card.value > best_value:
                    best_value = cell.card.value
                    best = (r, c)
        return best

    def choose_action(self, state: GameState) -> ActionType:
        layout = state.players[state.player_index].layout
        drawn = state.drawn_card
        face_down = layout.face_down_positions()
        worst = self._worst_face_up(layout)
        if worst is not None and drawn is not None and drawn.value < layout.grid[worst[0]][worst[1]].card.value:
            return ActionType.SWAP
        if face_down:
            return ActionType.DISCARD_AND_FLIP
        return ActionType.SWAP

    def choose_swap_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        face_down = layout.face_down_positions()
        if face_down:
            return face_down[0]
        worst = self._worst_face_up(layout)
        return worst if worst is not None else (0, 0)

    def choose_flip_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        face_down = layout.face_down_positions()
        return face_down[0] if face_down else (0, 0)


class MatchSeekingStrategy(GreedyStrategy):
    """Greedy, but actively completes or builds toward column matches when the
    drawn card's value lines up with cards already on the board."""

    def _match_opportunity(self, layout: Layout, value: int) -> Optional[tuple[str, tuple[int, int]]]:
        """'complete' if the drawn value finishes a column (2 face-up matches,
        1 face-down slot open); 'build' if it starts a second match in a column
        that only has one face-up card of that value and an open face-down slot."""
        build_target = None
        for c in range(COLS):
            column = [(r, layout.grid[r][c]) for r in range(ROWS)]
            if any(cell.cleared for _, cell in column):
                continue
            face_up_matches = [r for r, cell in column if cell.face_up and cell.card.value == value]
            face_down = [(r, cell) for r, cell in column if not cell.face_up]
            if len(face_up_matches) == 2 and len(face_down) == 1:
                return "complete", (face_down[0][0], c)
            if len(face_up_matches) == 1 and face_down and build_target is None:
                build_target = (face_down[0][0], c)
        return ("build", build_target) if build_target else None

    def choose_draw_source(self, state: GameState) -> DrawSource:
        if state.discard_top is not None:
            layout = state.players[state.player_index].layout
            opportunity = self._match_opportunity(layout, state.discard_top.value)
            if opportunity is not None and opportunity[0] == "complete":
                return DrawSource.DISCARD
        return super().choose_draw_source(state)

    def choose_action(self, state: GameState) -> ActionType:
        layout = state.players[state.player_index].layout
        if state.drawn_card is not None and self._match_opportunity(layout, state.drawn_card.value) is not None:
            return ActionType.SWAP
        return super().choose_action(state)

    def choose_swap_position(self, state: GameState) -> tuple[int, int]:
        layout = state.players[state.player_index].layout
        if state.drawn_card is not None:
            opportunity = self._match_opportunity(layout, state.drawn_card.value)
            if opportunity is not None:
                return opportunity[1]
        return super().choose_swap_position(state)


class Player:
    def __init__(self, name: str, strategy: Optional[Strategy] = None):
        self.name = name
        self.strategy = strategy or RandomStrategy()
        self.layout: Optional[Layout] = None
        self.total_score = 0
        self.round_scores: list[int] = []

    def __repr__(self) -> str:
        return f"Player({self.name}, total={self.total_score})"


@dataclass
class RoundResult:
    scores: dict[str, int]
    finisher: str
    doubled: bool


@dataclass
class GameResult:
    winner: str
    final_scores: dict[str, int]
    rounds: list[RoundResult] = field(default_factory=list)


class Game:
    def __init__(
        self,
        strategies: list[Strategy],
        player_names: Optional[list[str]] = None,
        score_limit: int = DEFAULT_SCORE_LIMIT,
        apply_finisher_penalty: bool = True,
    ):
        if not 2 <= len(strategies) <= 4:
            raise ValueError("Skyjo supports 2 to 4 players")
        names = player_names or [f"Player {i + 1}" for i in range(len(strategies))]
        self.players = [Player(name, strat) for name, strat in zip(names, strategies)]
        self.score_limit = score_limit
        self.apply_finisher_penalty = apply_finisher_penalty
        self.counter = CardCounter()
        self.deck: Optional[Deck] = None
        self.discard: Optional[DiscardPile] = None
        self.round_number = 0
        self.current_player_index = 0
        self.finisher_index: Optional[int] = None
        self.turns_since_finish = 0
        self.round_results: list[RoundResult] = []

    def _unseen_counts(self) -> Counter:
        return self.counter.unseen(self.deck, self.discard, self.players)

    def _draw_from_deck(self) -> Card:
        if len(self.deck) == 0:
            rest = self.discard.take_rest_for_reshuffle()
            self.deck.refill_from(rest)
        return self.deck.draw()

    def setup_round(self) -> None:
        self.deck = Deck()
        self.discard = DiscardPile()
        for player in self.players:
            cards = [self.deck.draw() for _ in range(CARDS_PER_LAYOUT)]
            player.layout = Layout(cards)
        self.discard.add(self.deck.draw())
        for player in self.players:
            for row, col in player.strategy.choose_initial_flips(player.layout):
                player.layout.reveal(row, col)
        self.current_player_index = self._starting_player_index()
        self.finisher_index = None
        self.turns_since_finish = 0

    def _starting_player_index(self) -> int:
        totals = [sum(p.layout.visible_values()) for p in self.players]
        return totals.index(max(totals))

    def _state_for(self, player_index: int, drawn_card: Optional[Card] = None) -> GameState:
        return GameState(
            player_index=player_index,
            players=self.players,
            discard_top=self.discard.top(),
            deck_remaining=len(self.deck),
            unseen_counts=self._unseen_counts(),
            drawn_card=drawn_card,
        )

    def _take_turn(self, player_index: int) -> None:
        player = self.players[player_index]
        state = self._state_for(player_index)
        source = player.strategy.choose_draw_source(state)
        drawn = self.discard.take_top() if source == DrawSource.DISCARD else self._draw_from_deck()

        state = self._state_for(player_index, drawn_card=drawn)
        action = player.strategy.choose_action(state)
        if not player.layout.face_down_positions():
            action = ActionType.SWAP

        if action == ActionType.SWAP:
            row, col = player.strategy.choose_swap_position(state)
            old_card = player.layout.replace(row, col, drawn)
            self.discard.add(old_card)
        else:
            self.discard.add(drawn)
            row, col = player.strategy.choose_flip_position(state)
            player.layout.reveal(row, col)

        cleared = player.layout.check_and_clear_columns()
        for card in cleared:
            self.discard.add(card)

    def is_round_over(self) -> bool:
        return self.finisher_index is not None and self.turns_since_finish >= len(self.players) - 1

    def step_turn(self) -> None:
        """Advance exactly one turn; resumable, so a cloned mid-round Game can continue from here."""
        idx = self.current_player_index
        self._take_turn(idx)
        if self.finisher_index is None and self.players[idx].layout.is_fully_revealed():
            self.finisher_index = idx
        self.current_player_index = (idx + 1) % len(self.players)
        if self.finisher_index is not None:
            self.turns_since_finish += 1

    def score_round(self) -> RoundResult:
        scores = {p.name: p.layout.score() for p in self.players}
        finisher = self.players[self.finisher_index].name
        lowest = min(scores.values())
        doubled = False
        if self.apply_finisher_penalty and scores[finisher] != lowest:
            scores[finisher] *= FINISHER_PENALTY_MULTIPLIER
            doubled = True

        for player in self.players:
            player.round_scores.append(scores[player.name])
            player.total_score += scores[player.name]

        result = RoundResult(scores=scores, finisher=finisher, doubled=doubled)
        self.round_results.append(result)
        return result

    def play_round(self) -> RoundResult:
        self.round_number += 1
        self.setup_round()
        while not self.is_round_over():
            self.step_turn()
        return self.score_round()

    def play_game(self) -> GameResult:
        while max(p.total_score for p in self.players) < self.score_limit:
            self.play_round()
        winner = min(self.players, key=lambda p: p.total_score).name
        final_scores = {p.name: p.total_score for p in self.players}
        return GameResult(winner=winner, final_scores=final_scores, rounds=self.round_results)

    def render_text(self) -> str:
        blocks = []
        for player in self.players:
            header = f"{player.name} (score so far: {player.total_score})"
            blocks.append(header + "\n" + player.layout.render_text())
        board = "\n\n".join(blocks)
        discard_top = self.discard.top() if self.discard else None
        deck_left = len(self.deck) if self.deck else 0
        footer = f"\nDiscard top: {discard_top}   Deck remaining: {deck_left}"
        text = board + footer
        print(text)
        return text

    def plot_board(self, ax=None):
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(3 * len(self.players), 4))

        for p_idx, player in enumerate(self.players):
            x_offset = p_idx * (COLS + 1)
            ax.text(x_offset + COLS / 2 - 0.5, ROWS + 0.5, player.name, ha="center", fontsize=10, weight="bold")
            for r in range(ROWS):
                for c in range(COLS):
                    cell = player.layout.grid[r][c]
                    x, y = x_offset + c, ROWS - r - 1
                    if cell.cleared:
                        color = "white"
                        label = ""
                    elif cell.face_up:
                        color = "#cfe8cf"
                        label = str(cell.card.value)
                    else:
                        color = "#888888"
                        label = "?"
                    rect = patches.Rectangle((x, y), 0.9, 0.9, facecolor=color, edgecolor="black")
                    ax.add_patch(rect)
                    if label:
                        ax.text(x + 0.45, y + 0.45, label, ha="center", va="center", fontsize=9)

        ax.set_xlim(-0.5, len(self.players) * (COLS + 1))
        ax.set_ylim(-0.5, ROWS + 1)
        ax.axis("off")
        if created_fig:
            plt.tight_layout()
            return fig
        return ax

    def card_count_summary(self) -> dict:
        return {
            "unseen": dict(self._unseen_counts()),
            "discard": dict(self.counter.in_discard(self.discard)),
            "visible_in_layouts": {k: dict(v) for k, v in self.counter.visible_in_layouts(self.players).items()},
            "deck_remaining": len(self.deck),
        }


def simulate_matches(strategy_factories: list[Callable[[], Strategy]], n_games: int = 1000, **game_kwargs) -> Counter:
    """Run many games between the given strategy builders; return win counts by seat index."""
    wins = Counter()
    for _ in range(n_games):
        strategies = [factory() for factory in strategy_factories]
        game = Game(strategies, **game_kwargs)
        result = game.play_game()
        winner_index = [p.name for p in game.players].index(result.winner)
        wins[winner_index] += 1
    return wins


if __name__ == "__main__":
    demo = Game([RandomStrategy(), GreedyStrategy(), GreedyStrategy(), RandomStrategy()])
    outcome = demo.play_game()
    print("Winner:", outcome.winner)
    print("Final scores:", outcome.final_scores)
    print("Rounds played:", len(outcome.rounds))
    demo.render_text()
    print("Card count summary:", demo.card_count_summary())
