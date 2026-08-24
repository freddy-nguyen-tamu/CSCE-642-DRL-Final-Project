from rl_trading.environments.reward import calculate_reward


def test_positive_growth_has_positive_base_reward():
    """Reward growth and keep penalties at zero."""
    reward = calculate_reward(
        previous_value=100.0,
        current_value=110.0,
        turnover=0.0,
        drawdown=0.0,
        turnover_penalty=0.0,
        drawdown_penalty=0.0,
    )

    assert reward > 0
