# Skyjo: a simple mental algorithm for near-optimal play

This is the distilled output of the project's value-maximizing policy search:
a self-play-trained linear value model (`models/gen3.json`) reduced to a
short set of human-usable rules. It is not a formal Nash equilibrium (Skyjo's
state space is far too large to solve exactly), but a validated
value-maximizing best-response policy — the practical substitute for one.

## How this was derived

1. **Monte Carlo value estimation.** For any game state, clone it with the
   hidden cards "determinized" (dealt a plausible real assignment) and roll
   the round forward to scoring, repeated across many samples, to estimate
   the expected outcome of each candidate action.
2. **Exact 1-ply expectimax on top of that.** A player's own SWAP actions are
   deterministic given their layout, so only the DECK-draw and FLIP-reveal
   values need an expectation — computed exactly over the small, finite
   distribution of currently-unseen card values, no sampling needed.
3. **A cheap closed-form approximation**, fit by linear regression on three
   features (`expected_total_minus_best_opponent`, `hidden_count`,
   `near_complete_columns`), trained so it's fast enough to search every
   candidate action at every decision point.
4. **Self-play.** Four generations were trained, each generation's players
   all using the previous generation's policy, so the value estimates (and
   the policy built on them) become self-consistent rather than just "good
   against weak opponents." All four generations swept a naive baseline
   strategy 40–0, confirming all are strong, dominant policies; the 4th
   generation (`gen3`) was used here because its `near_complete_columns`
   coefficient converged to essentially exactly 0, collapsing the model to
   just two active features — the version simple rules could be read off of
   most cleanly.
5. **Validation.** The rules below were checked against `gen3`'s own
   decisions across hundreds of real sampled game states (mixed opponents,
   mid-round): **98.2% agreement on which cell to place into, 98.7%
   agreement on deck-vs-discard.** Every remaining disagreement was a
   genuine near-tie between two very close options, not a rule failure.

## The key structural finding

**Your opponents' boards don't affect which move is locally best for you —
only how far ahead or behind the game you end up.** The value model's
opponent-relative term is the same constant across every one of your own
candidate actions at a single decision point, so it cancels out of the
comparison entirely. You still care about the game being close or not
(that's what should drive how aggressively you play overall), but when
picking *which specific action* to take right now, you can ignore what's on
everyone else's board.

## The algorithm

Let **v** be the card in question (the one you drew, or the one sitting on
top of the discard pile) and let **mean unseen ≈ 5** (the average value of a
fresh/average deck — recompute roughly if the deck is unusually depleted of
high or low cards).

**Step 1 — Is there a free match?**
If v matches two cards already face-up in one of your columns (with the
third cell in that column still face-down), take it and complete the match —
**always**, regardless of how high or low the matched value is. This holds
even for negative-value matches; completing clears the whole column.

**Step 2 — No match. Where does v go?**
Compare:
- **Swap it for your single worst (highest-value) face-up card** — worth it
  once v is about half a point or more below that card's value.
- **Swap it into an empty face-down slot** — worth it once v is below
  roughly `mean unseen + 0.45` (≈ 5.5 against a typical deck).
- **Flip a hidden cell instead of using v at all** (discard v, reveal a
  random card) — this has a small, constant expected edge of about **+0.46**
  benefit regardless of v, so it's your fallback once neither swap option is
  clearly good.
- **Exception:** if you have a *near-complete* column (2 matching face-up
  cards + 1 face-down cell, no card in hand to complete it directly), flip
  **that specific slot** ahead of any other random flip — it's a strict
  upgrade: either it matches and clears the column, or it doesn't and you're
  no worse off than an ordinary flip.

Take whichever of these gives the best (lowest-cost) outcome.

**Step 3 — Deck or discard?**
Before drawing, estimate what you'd do with the visible discard card versus
what you'd expect from a blind deck draw:
- If the discard card would complete a match, take it.
- Otherwise, take the discard only if it clearly beats your worst face-up
  card, or comfortably undercuts `mean unseen`, by enough margin that it's
  better than the *average* outcome of a blind draw (not just an okay
  outcome — the deck's blind-draw expectation is pulled down by its own
  chance of hitting a great card, including its own small chance of handing
  you a match).
- When in doubt (the discard card is mediocre — within a point or two of
  your worst face-up card and not far under the deck average), draw blind
  from the deck instead.

## Worked example

You have face-up cards 1, 3, 9 and one face-down cell left in that column's
neighbor, plus two more hidden cells elsewhere. Discard shows a 2; mean
unseen ≈ 5.

- No match available (no column has 2 matching face-up cards).
- Worst face-up card = 9. Discard value 2 is 7 points below it → swapping
  the discard for the 9 is clearly good (well past the ~0.5 margin).
- Compare to drawing blind: 2 is also comfortably under `mean unseen + 0.45
  ≈ 5.5`, but swapping for the 9 is the better of the two options here.
- **Take the discard, swap it for the 9.**

## Caveats

- This is read off a *linear* approximation to a Monte-Carlo-estimated
  value function — it's very accurate in the regions sampled (mid-round,
  mixed opponent skill) but hasn't been stress-tested on extreme
  states (e.g. very early round, one player about to finish).
- The flip-the-near-complete-slot and unconditional-match rules assume the
  coefficient on `near_complete_columns` stays at/near 0, as it does in
  `gen3`. If this model is retrained from scratch, re-check that coefficient
  before trusting this rule set.
- Thresholds (0.45, 0.46, mean unseen ≈ 5) are specific to `gen3`'s fitted
  coefficients (`expected_total_minus_best_opponent ≈ 1.01`, `hidden_count ≈
  0.46`, intercept ≈ 0.14) — they'll drift slightly with a different trained
  model, though the *shape* of the rules (match > compare swap options >
  flip, with near-complete slots prioritized) should hold.
