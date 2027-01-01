"""Pure-function gating tests for roulade_feet_launch (force) + roulade_launch_vz."""
import math

import torch

from mjlab_microduck.tasks import mdp as microduck_mdp


class _SensorData:
    def __init__(self, force, found):
        self.force = force
        self.found = found


class _Sensor:
    def __init__(self, data):
        self.data = data


class _AssetData:
    def __init__(self, vz):
        self.root_link_lin_vel_w = torch.zeros(len(vz), 3)
        self.root_link_lin_vel_w[:, 2] = torch.as_tensor(vz, dtype=torch.float32)


class _Asset:
    def __init__(self, vz):
        self.data = _AssetData(vz)


class _Scene(dict):
    def __init__(self, sensor_data, vz):
        super().__init__({"robot": _Asset(vz)})
        self.sensors = {"feet": _Sensor(sensor_data)}


class _Model:
    def __init__(self, body_mass):
        self.body_mass = body_mass


class _Sim:
    def __init__(self, body_mass):
        self.model = _Model(body_mass)


class _Env:
    def __init__(self, forces_x, accum_rad, vz=None, mass_kg=1.0, found=None):
        n = len(forces_x)
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = 0.02
        self.common_step_counter = 11
        force = torch.zeros(n, 1, 3)
        force[:, 0, 0] = torch.as_tensor(forces_x, dtype=torch.float32)
        if found is None:
            found = [1.0] * n
        found_t = torch.as_tensor(found, dtype=torch.float32).view(n, 1)
        if vz is None:
            vz = [0.0] * n
        self.scene = _Scene(_SensorData(force, found_t), vz)
        self.sim = _Sim(torch.full((n, 1), float(mass_kg)))
        microduck_mdp._roulade_state(self)
        accum = torch.as_tensor(accum_rad, dtype=torch.float32)
        self._roulade_accum = accum.clone()
        self._roulade_max = accum.clone()
        self._roulade_paid = accum.clone()
        self._roulade_last_update_step = self.common_step_counter


def test_feet_launch_pays_only_push_above_weight_in_window():
    W = 9.81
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
    assert torch.allclose(out, torch.tensor([0.0, 0.25, 0.5, 1.0]), atol=1e-6)


def test_launch_vz_pays_upward_planted_in_window():
    env = _Env(
        forces_x=[1.0] * 5,
        accum_rad=[math.radians(30.0), math.radians(30.0), math.radians(30.0),
                   math.radians(90.0), math.radians(30.0)],
        vz=[0.5, -0.2, 0.5, 0.5, 0.0],
        found=[1.0, 1.0, 0.0, 1.0, 1.0],
    )
    out = microduck_mdp.roulade_launch_vz(
        env, feet_sensor_name="feet", angle_hi=math.radians(60.0), vz_scale=0.5,
    )
    assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]), atol=1e-6)


def test_launch_vz_ramps_linear_below_scale():
    env = _Env(
        forces_x=[1.0] * 4,
        accum_rad=[math.radians(20.0)] * 4,
        vz=[0.0, 0.125, 0.25, 0.5],
    )
    out = microduck_mdp.roulade_launch_vz(
        env, feet_sensor_name="feet", angle_hi=math.radians(60.0), vz_scale=0.5,
    )
    assert torch.allclose(out, torch.tensor([0.0, 0.25, 0.5, 1.0]), atol=1e-6)
