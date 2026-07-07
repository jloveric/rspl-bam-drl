from rl.env_wrappers import EpisodeMonitorEnv


def test_episode_monitor_env_records_standard_episode_info_on_done() -> None:
    """Terminal infos should expose SB3-compatible episode return and length."""

    env = object.__new__(EpisodeMonitorEnv)
    env._episode_return = 3.25
    env._episode_length = 2
    env._episode_start_time = 100.0
    info = {}

    env._record_episode_monitor_step(
        info,
        reward=1.75,
        terminated=True,
        truncated=False,
        now=103.5,
    )

    assert info["episode"]["r"] == 5.0
    assert info["episode"]["l"] == 3
    assert info["episode"]["t"] == 3.5
    assert info["episode_reward"] == 5.0
    assert info["episode_length"] == 3
