"""PPO under the finish-only reward (limitation L11.3, ADR-142)."""

from neurodrive.core.rng import make_rng
from neurodrive.env.feedback import RewardParams
from neurodrive.env.track import load_tracks
from neurodrive.experiment.exam import DEFAULT_TRACKS_DIR
from neurodrive.learn.rl.ppo import PPOLearner, PPOSettings
from neurodrive.learn.rl.rollout import TrackEnv

(LOOP,) = load_tracks(["train_loop_01"], DEFAULT_TRACKS_DIR)
FINISH_ONLY = RewardParams(crash_penalty=0.0, finish_bonus=1.0, finish_only=True)


def test_random_weights_earn_nothing_under_the_finish_only_reward():
    """Untrained cars never finish, so every return of the update is exactly 0."""
    env = TrackEnv(LOOP, 4, target_laps=2, reward=FINISH_ONLY)
    learner = PPOLearner(PPOSettings(epochs=1, minibatches=1), env, make_rng(20))
    metrics = learner.train_unit().metrics
    assert metrics["mean_return"] == 0.0 and metrics["max_return"] == 0.0
