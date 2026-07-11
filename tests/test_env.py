from othello_env.board import BLACK
from othello_env.env import MAX_INVALID_ATTEMPTS_PER_TURN, load_environment
from othello_env.policies import MinimaxPolicy, RandomPolicy


class ScriptedPolicy:
    """Returns a fixed sequence of raw completions, one per call, for testing
    env_response's handling of malformed / illegal responses."""

    name = "scripted-policy"

    def __init__(self, script):
        self._script = list(script)
        self._i = 0

    def act(self, board, player, state_text):
        response = self._script[self._i]
        self._i = min(self._i + 1, len(self._script) - 1)
        return response


def test_random_vs_random_full_game_completes():
    env = load_environment(opponent_name="random")
    result = env.run_episode(RandomPolicy(seed=1), seed=1)
    assert result.outcome.winner in (1, -1, None)
    assert result.outcome.black_count + result.outcome.white_count <= 64
    assert result.trajectory[0]["role"] == "system"
    assert result.rewards["win_loss"] == {1: 1.0, -1: -1.0, None: 0.0}[result.outcome.winner]


def test_minimax_policy_vs_random_opponent_wins_more_than_it_loses():
    env = load_environment(opponent_name="random", max_turns=200)
    wins = losses = 0
    for seed in range(8):
        result = env.run_episode(MinimaxPolicy(depth=2, randomness=0.0, seed=seed), seed=seed)
        if result.outcome.winner == 1:
            wins += 1
        elif result.outcome.winner == -1:
            losses += 1
    assert wins > losses, f"wins={wins} losses={losses}"


def test_env_response_retries_on_invalid_move_then_accepts_legal_one():
    env = load_environment(opponent_name="random", max_turns=1)
    state = env.init_state(seed=0)
    legal = state.board.legal_moves_alg(BLACK)
    assert legal, "expected at least one legal opening move"

    # First attempt: malformed (no <move> tag) -> should be rejected, not applied.
    reply = env.env_response(state, "I will think about it.")
    assert "not a valid move" in reply
    assert state.total_invalid_attempts == 1
    assert state.turn == 0

    # Second attempt: well-formatted but references a square that isn't legal.
    reply = env.env_response(state, "<think>trying a1</think><move>a1</move>")
    assert "not a valid move" in reply
    assert state.total_invalid_attempts == 2

    # Third attempt: a real legal move -> should be applied and advance the turn.
    good_move = legal[0]
    reply = env.env_response(state, f"<think>ok, {good_move} it is</think><move>{good_move}</move>")
    assert state.turn == 1
    assert state.invalid_attempts_this_turn == 0
    assert state.total_invalid_attempts == 2  # unchanged by the successful move
    assert state.num_completions == 3
    assert state.well_formatted_completions == 2  # the malformed first attempt doesn't count


def test_forfeits_after_too_many_invalid_attempts_in_one_turn():
    env = load_environment(opponent_name="random")
    state = env.init_state(seed=0)
    for _ in range(MAX_INVALID_ATTEMPTS_PER_TURN):
        env.env_response(state, "<think>nope</think><move>z9</move>")
        assert not state.done
    # One more invalid attempt should tip it over into a forfeit.
    reply = env.env_response(state, "<think>nope again</think><move>z9</move>")
    assert state.done
    assert "Forfeiting" in reply


def test_scripted_invalid_then_legal_matches_manual_env_response():
    env = load_environment(opponent_name="random", max_turns=1)
    legal = env.init_state(seed=0).board.legal_moves_alg(BLACK)
    policy = ScriptedPolicy(
        [
            "no move tag here",
            f"<think>ok</think><move>{legal[0]}</move>",
        ]
    )
    result = env.run_episode(policy, seed=0)
    assert result.outcome.num_invalid_move_attempts == 1
    assert result.outcome.num_turns == 1
