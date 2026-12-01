from recall_fetch.envs.field import MOVE_FORWARD, TURN_LEFT
from recall_fetch.envs.recall import RecallEnv
from recall_fetch.recording import play_episode


def test_every_frame_has_a_snapshot_stats_and_rays():
    episode = play_episode(RecallEnv(max_steps=50), lambda observation: MOVE_FORWARD, seed=0)

    assert len(episode.frames) == len(episode.stats) == len(episode.ray_readings)
    assert episode.stats[0]["steps"] == "0"


def test_frames_are_separate_snapshots():
    episode = play_episode(RecallEnv(max_steps=10), lambda observation: MOVE_FORWARD, seed=0)

    assert episode.frames[0].dog.x != episode.frames[-1].dog.x or (
        episode.frames[0].dog.y != episode.frames[-1].dog.y
    )


def test_outcome_is_recorded_on_the_last_frame():
    episode = play_episode(RecallEnv(max_steps=10), lambda observation: TURN_LEFT, seed=0)

    assert episode.outcome == "hit the step limit"
    assert episode.stats[-1]["outcome"] == episode.outcome
    assert "outcome" not in episode.stats[0]


def test_same_seed_gives_same_episode():
    first = play_episode(RecallEnv(max_steps=50), lambda observation: MOVE_FORWARD, seed=4)
    second = play_episode(RecallEnv(max_steps=50), lambda observation: MOVE_FORWARD, seed=4)

    assert [f.dog for f in first.frames] == [f.dog for f in second.frames]
    assert [f.owner for f in first.frames] == [f.owner for f in second.frames]
    assert first.total_reward == second.total_reward
