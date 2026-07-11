"""Pure-Python Othello (Reversi) game engine.

No third-party dependencies. This module owns every rule of the game: legal
move generation, disc flipping, turn passing, and terminal / scoring logic.
Everything else in this package (opponents, rewards, the RL environment)
builds on top of the small public surface defined here.

Board coordinates are 0-indexed (row, col) with row 0 / col 0 at the top-left.
Algebraic coordinates follow standard Othello notation: columns a-h (left to
right), rows 1-8 (top to bottom), e.g. "d3" == (row=2, col=3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

EMPTY = 0
BLACK = 1
WHITE = -1

_DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

_COLS = "abcdefgh"


def opponent(player: int) -> int:
    """Return the other player's disc color."""
    if player not in (BLACK, WHITE):
        raise ValueError(f"player must be BLACK or WHITE, got {player}")
    return -player


def coord_to_alg(row: int, col: int) -> str:
    """(row, col) -> algebraic notation, e.g. (2, 3) -> 'd3'."""
    return f"{_COLS[col]}{row + 1}"


def alg_to_coord(move: str) -> tuple[int, int]:
    """Algebraic notation -> (row, col), e.g. 'd3' -> (2, 3). Raises ValueError."""
    move = move.strip().lower()
    if len(move) != 2 or move[0] not in _COLS or not move[1].isdigit():
        raise ValueError(f"'{move}' is not a valid Othello coordinate (expected e.g. 'd3')")
    col = _COLS.index(move[0])
    row = int(move[1]) - 1
    if not (0 <= row <= 7):
        raise ValueError(f"'{move}' is out of range (row must be 1-8)")
    return row, col


class IllegalMoveError(Exception):
    """Raised when Board.apply_move is asked to play an illegal move."""


@dataclass
class Board:
    """Mutable 8x8 Othello board with standard starting position."""

    grid: list[list[int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.grid:
            self.grid = [[EMPTY] * 8 for _ in range(8)]
            self.grid[3][3] = WHITE
            self.grid[3][4] = BLACK
            self.grid[4][3] = BLACK
            self.grid[4][4] = WHITE

    def copy(self) -> "Board":
        return Board(grid=[row[:] for row in self.grid])

    def at(self, row: int, col: int) -> int:
        return self.grid[row][col]

    @staticmethod
    def _in_bounds(row: int, col: int) -> bool:
        return 0 <= row <= 7 and 0 <= col <= 7

    def _flips_for_move(self, row: int, col: int, player: int) -> list[tuple[int, int]]:
        """Return the list of opponent discs that would flip if `player` played
        (row, col). Empty list means the move is illegal."""
        if not self._in_bounds(row, col) or self.grid[row][col] != EMPTY:
            return []
        opp = opponent(player)
        all_flips: list[tuple[int, int]] = []
        for d_row, d_col in _DIRECTIONS:
            line: list[tuple[int, int]] = []
            r, c = row + d_row, col + d_col
            while self._in_bounds(r, c) and self.grid[r][c] == opp:
                line.append((r, c))
                r, c = r + d_row, c + d_col
            if line and self._in_bounds(r, c) and self.grid[r][c] == player:
                all_flips.extend(line)
        return all_flips

    def is_legal_move(self, row: int, col: int, player: int) -> bool:
        return len(self._flips_for_move(row, col, player)) > 0

    def legal_moves(self, player: int) -> list[tuple[int, int]]:
        moves = []
        for row in range(8):
            for col in range(8):
                if self._flips_for_move(row, col, player):
                    moves.append((row, col))
        return moves

    def legal_moves_alg(self, player: int) -> list[str]:
        return [coord_to_alg(r, c) for r, c in self.legal_moves(player)]

    def has_any_legal_move(self, player: int) -> bool:
        for row in range(8):
            for col in range(8):
                if self._flips_for_move(row, col, player):
                    return True
        return False

    def apply_move(self, row: int, col: int, player: int) -> list[tuple[int, int]]:
        """Play `player`'s disc at (row, col), flipping bracketed opponent
        discs. Returns the list of flipped coordinates. Raises
        IllegalMoveError if the move is not legal."""
        flips = self._flips_for_move(row, col, player)
        if not flips:
            raise IllegalMoveError(
                f"{coord_to_alg(row, col)} is not a legal move for "
                f"{'BLACK' if player == BLACK else 'WHITE'}"
            )
        self.grid[row][col] = player
        for r, c in flips:
            self.grid[r][c] = player
        return flips

    def apply_move_alg(self, move: str, player: int) -> list[tuple[int, int]]:
        row, col = alg_to_coord(move)
        return self.apply_move(row, col, player)

    def is_full(self) -> bool:
        return all(cell != EMPTY for row in self.grid for cell in row)

    def is_terminal(self) -> bool:
        return self.is_full() or (
            not self.has_any_legal_move(BLACK) and not self.has_any_legal_move(WHITE)
        )

    def counts(self) -> dict[int, int]:
        black = sum(cell == BLACK for row in self.grid for cell in row)
        white = sum(cell == WHITE for row in self.grid for cell in row)
        return {BLACK: black, WHITE: white}

    def winner(self) -> int | None:
        """BLACK, WHITE, or None for a draw. Only meaningful once terminal."""
        counts = self.counts()
        if counts[BLACK] > counts[WHITE]:
            return BLACK
        if counts[WHITE] > counts[BLACK]:
            return WHITE
        return None

    def corners(self) -> list[tuple[int, int]]:
        return [(0, 0), (0, 7), (7, 0), (7, 7)]

    def render(self, to_move: int | None = None) -> str:
        """Render the board as the text block shown to the LLM policy."""
        symbols = {EMPTY: ".", BLACK: "B", WHITE: "W"}
        header = "   " + "  ".join(_COLS)
        lines = [header]
        for row in range(8):
            cells = "  ".join(symbols[self.grid[row][col]] for col in range(8))
            lines.append(f"{row + 1}  {cells}")
        counts = self.counts()
        lines.append(f"Score - Black: {counts[BLACK]}  White: {counts[WHITE]}")
        if to_move is not None:
            side = "Black" if to_move == BLACK else "White"
            legal = ", ".join(self.legal_moves_alg(to_move)) or "(none - turn is passed)"
            lines.append(f"{side} to move. Valid moves: {legal}")
        return "\n".join(lines)
