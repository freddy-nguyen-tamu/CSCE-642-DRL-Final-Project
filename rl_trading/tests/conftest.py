from __future__ import annotations

from collections import Counter, defaultdict
import platform
import sys
import time

import numpy as np
import pandas as pd
import pytest


TEST_SESSION = {
    "started_at": None,
    "results": [],
}

TEST_MARKERS = {}


def pytest_sessionstart(
    session,
) -> None:
    """Record session start and print environment details."""
    TEST_SESSION["started_at"] = time.perf_counter()

    terminal = session.config.pluginmanager.get_plugin(
        "terminalreporter"
    )

    if terminal is None:
        return

    terminal.write_sep(
        "=",
        "CSCEDRL TEST SESSION",
    )

    terminal.write_line(
        f"Python: {sys.version.split()[0]}"
    )

    terminal.write_line(
        f"Platform: {platform.platform()}"
    )

    terminal.write_line(
        f"Working directory: {session.config.rootpath}"
    )


def pytest_runtest_logreport(
    report,
) -> None:
    """Collect detailed call phase results."""
    if report.when != "call":
        return

    TEST_SESSION["results"].append(
        {
            "nodeid": report.nodeid,
            "outcome": report.outcome,
            "duration": report.duration,
        }
    )


def pytest_collection_modifyitems(
    session,
    config,
    items,
) -> None:
    """Record marker categories for collected tests."""
    TEST_MARKERS.clear()

    for item in items:
        markers = sorted(
            {
                marker.name
                for marker in item.iter_markers()
            }
        )

        TEST_MARKERS[
            item.nodeid
        ] = markers


def pytest_terminal_summary(
    terminalreporter,
    exitstatus,
    config,
) -> None:
    """Print detailed CSCEDRL test statistics."""
    results = TEST_SESSION["results"]

    terminalreporter.write_sep(
        "=",
        "CSCEDRL DETAILED RESULTS",
    )

    if not results:
        terminalreporter.write_line(
            "No completed test call results were recorded."
        )
        return

    outcome_counts = Counter(
        result["outcome"]
        for result in results
    )

    terminalreporter.write_line(
        f"Passed: {outcome_counts.get('passed', 0)}"
    )

    terminalreporter.write_line(
        f"Failed: {outcome_counts.get('failed', 0)}"
    )

    terminalreporter.write_line(
        f"Skipped: {outcome_counts.get('skipped', 0)}"
    )

    terminalreporter.write_line(
        f"Total call results: {len(results)}"
    )

    terminalreporter.write_line(
        f"Pytest exit status: {exitstatus}"
    )

    started_at = TEST_SESSION.get(
        "started_at"
    )

    if started_at is not None:
        elapsed = (
            time.perf_counter()
            - started_at
        )

        terminalreporter.write_line(
            f"Session elapsed: {elapsed:.3f} seconds"
        )

    terminalreporter.write_sep(
        "-",
        "RESULTS BY TEST FILE",
    )

    by_file = defaultdict(
        Counter
    )

    for result in results:
        file_name = (
            result["nodeid"].split("::", 1)[0]
        )

        by_file[file_name][
            result["outcome"]
        ] += 1

    for file_name in sorted(by_file):
        counts = by_file[file_name]

        terminalreporter.write_line(
            (
                f"{file_name}: "
                f"passed={counts.get('passed', 0)} "
                f"failed={counts.get('failed', 0)} "
                f"skipped={counts.get('skipped', 0)}"
            )
        )

    terminalreporter.write_sep(
        "-",
        "RESULTS BY TEST CATEGORY",
    )

    category_counts = defaultdict(
        Counter
    )

    for result in results:
        markers = TEST_MARKERS.get(
            result["nodeid"],
            [],
        )

        if not markers:
            markers = [
                "unmarked",
            ]

        for marker in markers:
            category_counts[marker][
                result["outcome"]
            ] += 1

    for marker in sorted(
        category_counts
    ):
        counts = category_counts[
            marker
        ]

        terminalreporter.write_line(
            (
                f"{marker}: "
                f"passed={counts.get('passed', 0)} "
                f"failed={counts.get('failed', 0)} "
                f"skipped={counts.get('skipped', 0)}"
            )
        )

    terminalreporter.write_sep(
        "-",
        "SLOWEST RECORDED TESTS",
    )

    slowest = sorted(
        results,
        key=lambda item: item["duration"],
        reverse=True,
    )[:10]

    for result in slowest:
        terminalreporter.write_line(
            (
                f"{result['duration']:.4f}s "
                f"{result['outcome'].upper():7} "
                f"{result['nodeid']}"
            )
        )


@pytest.fixture
def small_market_data() -> pd.DataFrame:
    """Create deterministic market rows and avoid external data."""
    dates = pd.date_range(
        "2026-01-01",
        periods=5,
        freq="D",
    )

    rows = []

    for index, timestamp in enumerate(dates):
        spy_open = 100.0 + index
        qqq_open = 200.0 + 2.0 * index

        rows.extend(
            [
                {
                    "timestamp": timestamp,
                    "symbol": "SPY",
                    "open": spy_open,
                    "high": spy_open + 2.0,
                    "low": spy_open - 1.0,
                    "close": spy_open + 1.0,
                    "volume": 1000.0 + index,
                },
                {
                    "timestamp": timestamp,
                    "symbol": "QQQ",
                    "open": qqq_open,
                    "high": qqq_open + 3.0,
                    "low": qqq_open - 1.0,
                    "close": qqq_open + 2.0,
                    "volume": 2000.0 + index,
                },
            ]
        )

    return pd.DataFrame(rows)


@pytest.fixture
def long_market_data() -> pd.DataFrame:
    """Create enough deterministic rows for trailing windows."""
    dates = pd.date_range(
        "2026-01-01",
        periods=80,
        freq="D",
    )

    rows = []

    for index, timestamp in enumerate(dates):
        for symbol, base, slope in [
            ("SPY", 100.0, 0.50),
            ("QQQ", 200.0, 0.80),
        ]:
            open_price = base + slope * index
            close_price = open_price + 1.0

            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": open_price,
                    "high": close_price + 1.0,
                    "low": open_price - 1.0,
                    "close": close_price,
                    "volume": 1000.0 + index,
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def environment_config() -> dict:
    """Create deterministic environment settings."""
    return {
        "initial_cash": 100000.0,
        "transaction_cost_rate": 0.001,
        "slippage_rate": 0.0005,
        "turnover_penalty": 0.001,
        "drawdown_penalty": 0.001,
        "feature_columns": ["close"],
    }


@pytest.fixture
def baseline_market_data() -> pd.DataFrame:
    """Create deterministic assets with distinct return and risk patterns."""
    dates = pd.date_range(
        "2026-03-01",
        periods=24,
        freq="D",
    )

    spy_returns = np.array(
        [
            0.004 + 0.001 * ((index % 3) - 1)
            for index in range(
                len(dates)
            )
        ],
        dtype=float,
    )

    qqq_returns = np.array(
        [
            0.008 + 0.003 * ((index % 4) - 1.5)
            for index in range(
                len(dates)
            )
        ],
        dtype=float,
    )

    prices = {
        "SPY": [100.0],
        "QQQ": [100.0],
    }

    for index in range(
        1,
        len(dates),
    ):
        prices["SPY"].append(
            prices["SPY"][-1]
            * (
                1.0
                + spy_returns[index]
            )
        )

        prices["QQQ"].append(
            prices["QQQ"][-1]
            * (
                1.0
                + qqq_returns[index]
            )
        )

    rows = []

    for index, timestamp in enumerate(
        dates
    ):
        for symbol in [
            "SPY",
            "QQQ",
        ]:
            close_price = float(
                prices[symbol][index]
            )

            open_price = (
                close_price
                * 0.999
            )

            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": open_price,
                    "high": close_price * 1.002,
                    "low": open_price * 0.998,
                    "close": close_price,
                    "volume": 1000.0 + index,
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def tiny_rl_market_data() -> pd.DataFrame:
    """Create short deterministic data for real RL training smoke tests."""
    dates = pd.date_range(
        "2026-04-01",
        periods=24,
        freq="D",
    )

    rows = []

    for index, timestamp in enumerate(
        dates
    ):
        for symbol_index, (
            symbol,
            base,
            slope,
        ) in enumerate(
            [
                (
                    "SPY",
                    100.0,
                    0.20,
                ),
                (
                    "QQQ",
                    120.0,
                    0.35,
                ),
            ]
        ):
            wave = (
                0.10
                * np.sin(
                    index / 3.0
                    + symbol_index
                )
            )

            open_price = (
                base
                + slope * index
                + wave
            )

            close_price = (
                open_price
                + 0.15
                + 0.05
                * np.cos(
                    index / 4.0
                    + symbol_index
                )
            )

            signal = float(
                np.sin(
                    index / 5.0
                    + symbol_index
                )
            )

            rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": symbol,
                    "open": open_price,
                    "high": max(
                        open_price,
                        close_price,
                    )
                    + 0.2,
                    "low": min(
                        open_price,
                        close_price,
                    )
                    - 0.2,
                    "close": close_price,
                    "volume": 1000.0 + index,
                    "signal": signal,
                }
            )

    return pd.DataFrame(rows)


@pytest.fixture
def tiny_rl_environment_config() -> dict:
    """Use bounded deterministic features for fast RL smoke tests."""
    return {
        "initial_cash": 10000.0,
        "transaction_cost_rate": 0.0001,
        "slippage_rate": 0.0001,
        "turnover_penalty": 0.0,
        "drawdown_penalty": 0.0,
        "feature_columns": [
            "signal",
        ],
    }


@pytest.fixture
def tiny_agent_configs() -> dict[str, dict]:
    """Use tiny CPU networks and short training horizons."""
    shared = {
        "learning_rate": 0.001,
        "gamma": 0.95,
        "seed": 123,
        "device": "cpu",
        "verbose": 0,
        "policy_kwargs": {
            "net_arch": [
                8,
                8,
            ],
        },
    }

    return {
        "ppo": {
            **shared,
            "total_timesteps": 16,
            "n_steps": 8,
            "batch_size": 8,
        },
        "sac": {
            **shared,
            "total_timesteps": 16,
            "buffer_size": 64,
            "learning_starts": 4,
            "batch_size": 8,
            "train_freq": 1,
            "gradient_steps": 1,
        },
        "td3": {
            **shared,
            "total_timesteps": 16,
            "buffer_size": 64,
            "learning_starts": 4,
            "batch_size": 8,
            "train_freq": 1,
            "gradient_steps": 1,
        },
    }
