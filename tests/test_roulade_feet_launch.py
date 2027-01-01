"""Pure-function gating tests for roulade_feet_launch (no env stepping)."""
import math

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp


class _Data:
    def __init__(self, omega_y):
        self.root_link_ang_vel_b = torch.zeros(len(omega_y), 3)
        self.root_link_ang_vel_b[:, 1] = torch.as_tensor(omega_y, dtype=torch.float32)


class _Asset:
    def __init__(self, omega_y):
        self.data = _Data(omega_y)


class _Found:
    def __init__(self, found):
        self.found = found


class _Sensor:
    def __init__(self, found):
        self.data = _Found(found)


class _Scene(dict):
    def __init__(self, omega_y, feet_found):
        super().__init__({"robot": _Asset(omega_y)})
        self.sensors = {"feet": _Sensor(feet_found)}


class _Env:
    def __init__(self, omega_y, feet_found, accum_rad):
        self.num_envs = len(omega_y)
        self.device = "cpu"
        self.step_dt = 0.02
        self.common_step_counter = 7
        self.scene = _Scene(omega_y, feet_found)
        microduck_mdp._roulade_state(self)  # lazily allocate the roulade state
        accum = torch.as_tensor(accum_rad, dtype=torch.float32)
        self._roulade_accum = accum.clone()
        self._roulade_max = accum.clone()
        self._roulade_paid = accum.clone()
        # Skip the accumulator integration this step (needs quat/support sensor).
        self._roulade_last_update_step = self.common_step_counter


def test_feet_launch_only_pays_planted_forward_in_window():
    # envs: [ideal, stalled (omega=0), feet off, past the window]
    env = _Env(
        omega_y=[2.0, 0.0, 2.0, 2.0],
        feet_found=torch.tensor([[1.0], [1.0], [0.0], [1.0]]),
        accum_rad=[math.radians(30.0), math.radians(30.0),
                   math.radians(30.0), math.radians(90.0)],
    )
    out = microduck_mdp.roulade_feet_launch(
        env, feet_sensor_name="feet",
        angle_hi=math.radians(60.0), omega_norm=2.0,
    )
    assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0, 0.0]), atol=1e-6)


def test_feet_launch_ramps_linearly_below_omega_norm():
    env = _Env(
        omega_y=[0.5, 1.0, 2.0, 4.0],
        feet_found=torch.ones(4, 1),
        accum_rad=[math.radians(20.0)] * 4,
    )
    out = microduck_mdp.roulade_feet_launch(
        env, feet_sensor_name="feet",
        angle_hi=math.radians(60.0), omega_norm=2.0,
    )
    # omega/2 clamped to [0, 1] -> [0.25, 0.5, 1.0, 1.0]
    assert torch.allclose(out, torch.tensor([0.25, 0.5, 1.0, 1.0]), atol=1e-6)
