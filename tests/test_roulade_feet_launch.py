"""Pure-function gating tests for roulade_feet_launch (force-based, no env stepping)."""
import math

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp


class _Data:
    def __init__(self, force):
        self.force = force  # (N, K, 3)


class _Sensor:
    def __init__(self, force):
        self.data = _Data(force)


class _Asset:
    def __init__(self):
        self.data = type("D", (), {})()


class _Scene(dict):
    def __init__(self, force):
        super().__init__({"robot": _Asset()})
        self.sensors = {"feet": _Sensor(force)}


class _Model:
    def __init__(self, body_mass):
        self.body_mass = body_mass  # (N, B)


class _Sim:
    def __init__(self, body_mass):
        self.model = _Model(body_mass)


class _Env:
    def __init__(self, forces_x, accum_rad, mass_kg=1.0):
        self.num_envs = len(forces_x)
        self.device = "cpu"
        self.step_dt = 0.02
        self.common_step_counter = 7
        force = torch.zeros(self.num_envs, 1, 3)
        force[:, 0, 0] = torch.as_tensor(forces_x, dtype=torch.float32)
        self.scene = _Scene(force)
        self.sim = _Sim(torch.full((self.num_envs, 1), float(mass_kg)))
        microduck_mdp._roulade_state(self)  # lazily allocate the roulade state
        accum = torch.as_tensor(accum_rad, dtype=torch.float32)
        self._roulade_accum = accum.clone()
        self._roulade_max = accum.clone()
        self._roulade_paid = accum.clone()
        # Skip the accumulator integration this step (needs quat/support sensor).
        self._roulade_last_update_step = self.common_step_counter


def test_feet_launch_pays_only_push_above_weight_in_window():
    W = 9.81  # mass 1.0 kg -> weight 9.81 N
    # forces: [2xW push, standing W, feet off 0, 1.5xW half push, past window]
    env = _Env(
        forces_x=[2.0 * W, W, 0.0, 1.5 * W, 2.0 * W],
        accum_rad=[math.radians(30.0), math.radians(30.0), math.radians(30.0),
                   math.radians(20.0), math.radians(90.0)],
    )
    out = microduck_mdp.roulade_feet_launch(
        env, feet_sensor_name="feet", angle_hi=math.radians(60.0),
        force_span=1.0, gravity=9.81,
    )
    assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0, 0.5, 0.0]), atol=1e-6)


def test_feet_launch_ramps_linearly_above_weight():
    W = 9.81
    env = _Env(
        forces_x=[1.0 * W, 1.25 * W, 1.5 * W, 2.0 * W],
        accum_rad=[math.radians(20.0)] * 4,
    )
    out = microduck_mdp.roulade_feet_launch(
        env, feet_sensor_name="feet", angle_hi=math.radians(60.0),
        force_span=1.0, gravity=9.81,
    )
    # excess over weight: [0, 0.25, 0.5, 1.0] x weight -> clamped to 1
    assert torch.allclose(out, torch.tensor([0.0, 0.25, 0.5, 1.0]), atol=1e-6)
