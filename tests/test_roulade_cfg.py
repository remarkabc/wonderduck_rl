"""Regression guards for the wonderduck roulade reward config.

model_11500 regressed (last known-good ONNX = model_9750). The change was the
post-roll neck_pitch/head_pitch POSITION penalty ``roulade_head_pos_l2``
(deadband 0.02 ~= 1.8deg, weight -0.4): it fought the ~10deg forward-neck
droop the probe proved is required for balance, and pinned the head (38% of
mass) to the sim default_joint_pos. It was removed; keep only the
head ACTION penalty (all 4 neck joints, post-roll).
"""
import math

import mjlab_microduck.wonderduck.tasks  # noqa: F401  (registers wonderduck tasks)

from mjlab_microduck.wonderduck.tasks.wonderduck_roulade_env_cfg import (
    make_roulade_config,
)


def test_head_pitch_position_penalty_stays_removed():
    cfg, _ = make_roulade_config()
    assert "roulade_head_pos_l2" not in cfg.rewards


def test_head_action_penalty_covers_all_neck_joints():
    cfg, _ = make_roulade_config()
    term = cfg.rewards["roulade_head_action_l2"]
    assert term.weight == -0.5
    # action-channel indices: 5,6 = neck_pitch/head_pitch, 7,8 = head_yaw/
    # head_roll. Retune 2 prices ALL 4 (the whip migrated to the pitch pair).
    assert tuple(term.params["joint_indices"]) == (5, 6, 7, 8)


def test_feet_launch_reward_is_registered():
    cfg, _ = make_roulade_config()
    term = cfg.rewards["roulade_feet_launch"]
    assert term.weight == 1.5
    assert term.params["feet_sensor_name"] == "feet_ground_contact"
    assert term.params["angle_lo"] == 0.0
    assert math.isclose(term.params["angle_hi"], math.radians(60.0))
    assert term.params["force_span"] == 1.0


def test_head_whip_retune_weights():
    """9750 -> hardware retune: shift momentum from head_roll whip to legs."""
    cfg, _ = make_roulade_config()
    assert cfg.rewards["roulade_countermovement"].weight == 1.0
    assert cfg.rewards["roulade_overspeed"].params["omega_max"] == 5.0
    assert cfg.rewards["roulade_overspeed"].weight == -0.5
    assert cfg.rewards["neck_action_rate_l2"].weight == -0.5


def test_launch_vz_reward_is_registered():
    cfg, _ = make_roulade_config()
    term = cfg.rewards["roulade_launch_vz"]
    assert term.weight == 2.0
    assert term.params["feet_sensor_name"] == "feet_ground_contact"
    assert term.params["angle_lo"] == 0.0
    assert math.isclose(term.params["angle_hi"], math.radians(60.0))
    assert term.params["vz_scale"] == 0.25


def test_foot_friction_range():
    cfg, _ = make_roulade_config()
    assert tuple(cfg.events["foot_friction"].params["ranges"]) == (0.2, 1.0)
