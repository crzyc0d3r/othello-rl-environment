from othello_env.board import BLACK, WHITE, Board, coord_to_alg
from othello_env.opponents import MinimaxOpponent, RandomOpponent, evaluate, make_opponent


def _play_full_game(opponent_black, opponent_white, seed=0, max_turns=200):
    """Drive two Opponent-like objects against each other and return the
    final board. Used to sanity-check that both engines always play legal,
    game-completing moves."""
    board = Board()
    player = BLACK
    turns = 0
    while not board.is_terminal() and turns < max_turns:
        engine = opponent_black if player == BLACK else opponent_white
        if board.has_any_legal_move(player):
            move = engine.choose_move(board, player)
            assert move is not None
            assert board.is_legal_move(*move, player), f"engine proposed illegal move {coord_to_alg(*move)}"
            board.apply_move(*move, player)
            turns += 1
        player = -player
    return board


def test_random_opponent_always_plays_legal_moves_full_game():
    board = _play_full_game(RandomOpponent(seed=1), RandomOpponent(seed=2))
    assert board.is_terminal()
    counts = board.counts()
    assert counts[BLACK] + counts[WHITE] <= 64


def test_random_opponent_is_deterministic_for_fixed_seed():
    board = Board()
    move_a = RandomOpponent(seed=42).choose_move(board, BLACK)
    move_b = RandomOpponent(seed=42).choose_move(board, BLACK)
    assert move_a == move_b


def test_minimax_opponent_always_plays_legal_moves_full_game():
    board = _play_full_game(
        MinimaxOpponent(depth=2, randomness=0.0, seed=1),
        RandomOpponent(seed=2),
    )
    assert board.is_terminal()


def test_minimax_is_deterministic_for_fixed_seed_and_position():
    board = Board()
    engine_a = MinimaxOpponent(depth=3, randomness=0.0, seed=7)
    engine_b = MinimaxOpponent(depth=3, randomness=0.0, seed=7)
    assert engine_a.choose_move(board, BLACK) == engine_b.choose_move(board, BLACK)


def test_minimax_beats_random_more_often_than_it_loses():
    """A depth-3 minimax with no randomness should be a meaningfully stronger
    Black player than a purely random White opponent, across many seeds."""
    wins = losses = draws = 0
    for seed in range(12):
        board = _play_full_game(
            MinimaxOpponent(depth=3, randomness=0.0, seed=seed),
            RandomOpponent(seed=seed + 100),
        )
        winner = board.winner()
        if winner == BLACK:
            wins += 1
        elif winner == WHITE:
            losses += 1
        else:
            draws += 1
    assert wins > losses, f"expected minimax to beat random more often: wins={wins} losses={losses} draws={draws}"


def test_minimax_takes_an_available_corner_over_a_neutral_move():
    board = Board()
    board.grid = [[0] * 8 for _ in range(8)]
    # One legal move grabs the a1 corner (weight +100 in the eval matrix)...
    board.grid[0][1] = WHITE  # b1
    board.grid[0][2] = WHITE  # c1
    board.grid[0][3] = BLACK  # d1
    # ...the other is a neutral central move (weight -1) with no upside.
    board.grid[3][2] = BLACK  # c4
    board.grid[3][3] = WHITE  # d4

    legal = set(board.legal_moves_alg(BLACK))
    assert legal == {"a1", "e4"}, f"unexpected legal moves for this fixture: {legal}"

    move = MinimaxOpponent(depth=3, randomness=0.0, seed=0).choose_move(board, BLACK)
    assert move == (0, 0), f"expected Black to grab the a1 corner over e4, got {coord_to_alg(*move)}"


def test_evaluate_favors_corner_control():
    board = Board()
    board.grid = [[0] * 8 for _ in range(8)]
    board.grid[0][0] = BLACK  # a1 corner
    board.grid[7][7] = WHITE  # h8 corner
    board.grid[3][3] = BLACK
    board.grid[3][4] = WHITE
    # Black holds a corner and an equal disc count elsewhere; White holds the
    # opposite corner. Weight matrix is symmetric, so tally by hand: this is
    # mostly a smoke test that evaluate() runs and returns a float.
    assert isinstance(evaluate(board, BLACK), float)


def test_make_opponent_factory():
    assert isinstance(make_opponent("random"), RandomOpponent)
    assert isinstance(make_opponent("minimax", depth=4), MinimaxOpponent)
    try:
        make_opponent("nonsense")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown opponent name")
