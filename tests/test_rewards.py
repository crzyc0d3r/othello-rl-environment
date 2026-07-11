from othello_env.board import BLACK, WHITE
from othello_env.rewards import (
    INVALID_MOVE_PENALTY_CAP,
    GameOutcome,
    combine_rewards,
    reward_format_compliance,
    reward_invalid_move_penalty,
    reward_piece_advantage,
    reward_win_loss,
)


def _outcome(**overrides) -> GameOutcome:
    defaults = dict(
        winner=None,
        black_count=32,
        white_count=32,
        num_turns=30,
        num_completions=30,
        num_well_formatted_completions=30,
        num_invalid_move_attempts=0,
    )
    defaults.update(overrides)
    return GameOutcome(**defaults)


def test_reward_win_loss():
    assert reward_win_loss(_outcome(winner=BLACK)) == 1.0
    assert reward_win_loss(_outcome(winner=WHITE)) == -1.0
    assert reward_win_loss(_outcome(winner=None)) == 0.0


def test_reward_piece_advantage_sign_and_scale():
    blowout = _outcome(black_count=60, white_count=4)
    assert reward_piece_advantage(blowout) > 0.5
    close_loss = _outcome(black_count=31, white_count=33)
    close = reward_piece_advantage(close_loss)
    assert -0.1 < close < 0
    # A close loss should score higher (less negative) than a blowout loss.
    blowout_loss = _outcome(black_count=4, white_count=60)
    assert reward_piece_advantage(close_loss) > reward_piece_advantage(blowout_loss)


def test_reward_format_compliance_fraction():
    assert reward_format_compliance(_outcome(num_completions=10, num_well_formatted_completions=5)) == 0.5
    assert reward_format_compliance(_outcome(num_completions=0, num_well_formatted_completions=0)) == 0.0
    assert reward_format_compliance(_outcome(num_completions=4, num_well_formatted_completions=4)) == 1.0


def test_reward_invalid_move_penalty_is_capped():
    small = reward_invalid_move_penalty(_outcome(num_invalid_move_attempts=1))
    large = reward_invalid_move_penalty(_outcome(num_invalid_move_attempts=100))
    assert small < 0
    assert large == -INVALID_MOVE_PENALTY_CAP
    assert small > large  # fewer mistakes should never be penalized harder


def test_combine_rewards_returns_component_breakdown_and_total():
    outcome = _outcome(winner=BLACK, black_count=40, white_count=24, num_invalid_move_attempts=2)
    result = combine_rewards(outcome)
    assert set(result) == {"win_loss", "piece_advantage", "format_compliance", "invalid_move_penalty", "total"}
    expected_total = sum(
        result[k] * w
        for k, w in {
            "win_loss": 1.0,
            "piece_advantage": 0.5,
            "format_compliance": 0.1,
            "invalid_move_penalty": 1.0,
        }.items()
    )
    assert abs(result["total"] - expected_total) < 1e-9


def test_combine_rewards_respects_custom_weights():
    outcome = _outcome(winner=BLACK)
    result = combine_rewards(outcome, weights={"win_loss": 2.0})
    assert result["total"] == 2.0  # every other component defaults to weight 0.0
