from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_trading.agents.factory import (
    create_agent,
    load_agent,
)
from rl_trading.environments.portfolio_env import (
    PortfolioEnv,
)
from rl_trading.evaluation.backtest import (
    run_agent_backtest,
)
from rl_trading.training.trainer import (
    train_agent,
)


@pytest.mark.rl_smoke
@pytest.mark.training
@pytest.mark.parametrize(
    "algorithm",
    [
        "ppo",
        "sac",
        "td3",
    ],
)
def test_real_agent_can_train_predict_save_and_backtest(
    algorithm: str,
    tiny_rl_market_data: pd.DataFrame,
    tiny_rl_environment_config: dict,
    tiny_agent_configs: dict[
        str,
        dict,
    ],
    tmp_path,
) -> None:
    training_environment = (
        PortfolioEnv(
            tiny_rl_market_data,
            tiny_rl_environment_config,
        )
    )

    agent = create_agent(
        algorithm,
        tiny_agent_configs[
            algorithm
        ],
    )

    trained = train_agent(
        agent,
        training_environment,
        seed=123,
    )

    assert trained is agent

    assert agent.model is not None

    observation, _ = (
        training_environment.reset(
            seed=123
        )
    )

    action = agent.predict(
        observation
    )

    assert action.shape == (
        training_environment.action_space.shape
    )

    assert np.isfinite(
        action
    ).all()

    assert (
        action
        >= training_environment.action_space.low
    ).all()

    assert (
        action
        <= training_environment.action_space.high
    ).all()

    saved_path = agent.save(
        tmp_path
        / f"{algorithm}_smoke_model"
    )

    assert saved_path.exists()

    assert (
        saved_path.suffix
        == ".zip"
    )

    loaded_agent = load_agent(
        algorithm,
        tiny_agent_configs[algorithm],
        saved_path,
    )
    loaded_action = loaded_agent.predict(
        observation
    )
    np.testing.assert_allclose(
        loaded_action,
        action,
        rtol=0.0,
        atol=1e-6,
        err_msg=(
            "Saved and reloaded agent must preserve "
            "deterministic prediction"
        ),
    )

    evaluation_environment = (
        PortfolioEnv(
            tiny_rl_market_data,
            tiny_rl_environment_config,
        )
    )

    history = run_agent_backtest(
        agent,
        evaluation_environment,
        strategy_name=algorithm,
    )

    assert len(history) == (
        tiny_rl_market_data[
            "timestamp"
        ].nunique()
    )

    assert (
        history[
            "portfolio_value"
        ] > 0.0
    ).all()

    assert np.isfinite(
        history[
            "portfolio_value"
        ]
    ).all()


@pytest.mark.rl_smoke
@pytest.mark.negative
@pytest.mark.parametrize(
    "algorithm",
    [
        "ppo",
        "sac",
        "td3",
    ],
)
def test_untrained_agent_rejects_predict_and_save(
    algorithm: str,
    tiny_agent_configs: dict[
        str,
        dict,
    ],
    tmp_path,
) -> None:
    agent = create_agent(
        algorithm,
        tiny_agent_configs[
            algorithm
        ],
    )

    with pytest.raises(
        RuntimeError,
        match="not been trained",
    ):
        agent.predict(
            np.zeros(
                6,
                dtype=np.float32,
            )
        )

    with pytest.raises(
        RuntimeError,
        match="not been trained",
    ):
        agent.save(
            tmp_path
            / algorithm
        )
