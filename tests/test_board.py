from othello_env.board import BLACK, EMPTY, WHITE, Board, IllegalMoveError, alg_to_coord, coord_to_alg


def test_initial_position():
    board = Board()
    assert board.at(3, 3) == WHITE  # d4
    assert board.at(3, 4) == BLACK  # e4
    assert board.at(4, 3) == BLACK  # d5
    assert board.at(4, 4) == WHITE  # e5
    assert board.counts() == {BLACK: 2, WHITE: 2}


def test_coord_conversions_round_trip():
    for row in range(8):
        for col in range(8):
            alg = coord_to_alg(row, col)
            assert alg_to_coord(alg) == (row, col)
    assert coord_to_alg(2, 3) == "d3"
    assert alg_to_coord("d3") == (2, 3)


def test_alg_to_coord_rejects_garbage():
    for bad in ["", "z9", "d0", "d9", "aa", "3d", "d"]:
        try:
            alg_to_coord(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_black_opening_moves_are_the_well_known_four():
    board = Board()
    # The four legal opening moves for Black in standard Othello.
    assert sorted(board.legal_moves_alg(BLACK)) == sorted(["c4", "d3", "e6", "f5"])
    # The starting position is symmetric under a 180-degree rotation with
    # colors swapped, so White (if it were White's turn) also has exactly
    # four legal moves -- the rotated mirror of Black's.
    assert sorted(board.legal_moves_alg(WHITE)) == sorted(["c5", "d6", "e3", "f4"])


def test_apply_move_flips_bracketed_discs():
    board = Board()
    flips = board.apply_move_alg("d3", BLACK)
    assert flips == [(3, 3)]  # d4 flips from White to Black
    assert board.at(2, 3) == BLACK  # the newly placed disc
    assert board.at(3, 3) == BLACK  # the flipped disc
    assert board.counts() == {BLACK: 4, WHITE: 1}


def test_illegal_move_raises():
    board = Board()
    try:
        board.apply_move_alg("a1", BLACK)  # no bracket in any direction
    except IllegalMoveError:
        pass
    else:
        raise AssertionError("expected IllegalMoveError for a1")

    try:
        board.apply_move_alg("d4", BLACK)  # occupied
    except IllegalMoveError:
        pass
    else:
        raise AssertionError("expected IllegalMoveError for occupied cell d4")


def test_copy_is_independent():
    board = Board()
    clone = board.copy()
    clone.apply_move_alg("d3", BLACK)
    assert board.at(2, 3) == EMPTY  # original untouched
    assert clone.at(2, 3) == BLACK


def test_is_terminal_on_full_board():
    board = Board()
    board.grid = [[BLACK] * 8 for _ in range(8)]
    assert board.is_terminal()
    assert board.winner() == BLACK


def test_winner_draw():
    board = Board()
    board.grid = [[BLACK if (r + c) % 2 == 0 else WHITE for c in range(8)] for r in range(8)]
    assert board.counts() == {BLACK: 32, WHITE: 32}
    assert board.winner() is None


def test_render_includes_valid_moves_for_side_to_move():
    board = Board()
    text = board.render(to_move=BLACK)
    assert "Black to move" in text
    for move in ["c4", "d3", "e6", "f5"]:
        assert move in text
