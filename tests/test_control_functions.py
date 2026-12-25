import numpy
from math import isclose
from pathlib import Path

import yaml

from loco_mujoco.environments import LocoEnv
from test_conf import *


# set Jax-backend to CPU
jax.config.update('jax_platform_name', 'cpu')
print(f"Jax backend device: {jax.default_backend()} \n")


def _create_env(backend, control_type="DefaultControl", control_params=None):
    DEFAULTS = {"horizon": 1000, "gamma": 0.99, "n_envs": 1}

    mjx_env = DummyHumamoidEnv(enable_mjx=backend == "jax",
                               control_type=control_type,
                               control_params=control_params,
                               **DEFAULTS)

    return mjx_env


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_DefaultControl(backend, mock_random):
    mjx_env = _create_env(backend, "DefaultControl")

    seed = 0
    key = jax.random.PRNGKey(seed)
    
    action = np.random.randn(mjx_env.info.action_space.shape[0])

    if backend == 'numpy':
        mjx_env.reset(key)
        mjx_env.step(action)

        print(f'\nmjx_env._data.ctrl[0]: {mjx_env._data.ctrl[0]}\nmjx_env._data.ctrl[6]: {mjx_env._data.ctrl[6]}')
        assert isclose(mjx_env._data.ctrl[0], 0.08000000000000002, abs_tol=1e-6)
        assert isclose(mjx_env._data.ctrl[6], 0.08000000000000002, abs_tol=1e-6)
    else:
        state = mjx_env.mjx_reset(key)
        action = jnp.array(action)
        state = mjx_env.mjx_step(state, action)

        print(f'\nstate.data.ctrl[0]: {state.data.ctrl[0]}\nstate.data.ctrl[6]: {state.data.ctrl[6]}')
        assert isclose(state.data.ctrl[0].item(), 0.08000000566244125, abs_tol=1e-6)
        assert isclose(state.data.ctrl[6].item(), 0.08000000566244125, abs_tol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_PDControl(backend, mock_random):
    p_gain = 1.0
    d_gain = 0.1
    control_params=dict(p_gain=p_gain, d_gain=d_gain)
    mjx_env = _create_env(backend, "PDControl", control_params=control_params)

    seed = 0
    key = jax.random.PRNGKey(seed)

    action = np.random.randn(mjx_env.info.action_space.shape[0])

    if backend == 'numpy':
        mjx_env.reset(key)
        mjx_env.step(action)
        print(f'\nmjx_env._data.ctrl[0]: {mjx_env._data.ctrl[0]}\nmjx_env._data.ctrl[6]: {mjx_env._data.ctrl[6]}')

        assert isclose(mjx_env._data.ctrl[0], -0.4, abs_tol=1e-6)
        assert isclose(mjx_env._data.ctrl[6], -0.4, abs_tol=1e-6)
    else:
        state = mjx_env.mjx_reset(key)
        action = jnp.array(action)
        state = mjx_env.mjx_step(state, action)

        print(f'\nstate.data.ctrl[0]: {state.data.ctrl[0]}\nstate.data.ctrl[6]: {state.data.ctrl[6]}')
        assert isclose(state.data.ctrl[0].item(), -0.4000000059604645, abs_tol=1e-6)
        assert isclose(state.data.ctrl[6].item(), -0.4000000059604645, abs_tol=1e-6)


@pytest.mark.parametrize("env_name", ["UnitreeG1", "UnitreeH1", "UnitreeH1v2", "UnitreeA1", "UnitreeGo2"])
def test_PDControl_uses_gains_of_robot(env_name):
    env_cls = LocoEnv.registered_envs[env_name]
    all_names = [actuator.name for actuator in env_cls(headless=True).mjspec.actuators]

    # five actuators in reversed order: the gains have to follow the actions, not the actuators of the model
    names = all_names[::-1][:5]
    env = env_cls(headless=True, actuation_spec=names, control_type="PDControl",
                  control_params=dict(scale_action_to_jnt_limits=False))

    for gains, used in [(env.p_gains, env._control_func._init_p_gain), (env.d_gains, env._control_func._init_d_gain)]:
        np.testing.assert_array_equal(used, [gains[n] for n in names] if isinstance(gains, dict) else gains)

    env.reset(jax.random.PRNGKey(0))
    env.step(np.zeros(len(names)))
    assert np.isfinite(env._data.qpos).all()


def test_default_control_of_UnitreeH1v2_follows_actuation_spec():
    env_cls = LocoEnv.registered_envs["UnitreeH1v2"]
    names = ["right_shoulder_pitch_joint", "left_knee_joint"]
    env = env_cls(headless=True, actuation_spec=names)

    np.testing.assert_array_equal(env._control_func._init_p_gain, [40.0, 300.0])


def test_PDControl_without_gains_of_robot():
    with pytest.raises(ValueError, match="DummyHumamoidEnv does not define `p_gains`"):
        _create_env("numpy", "PDControl")


@pytest.mark.parametrize("conf_path", sorted(Path(__file__).resolve().parents[1].glob(
    "examples/training_examples/*/conf*.yaml")), ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_position_control_of_examples(conf_path):
    conf = yaml.safe_load(conf_path.read_text())
    control = conf.get("control_config", {}).get("position_control")
    if control is None:
        pytest.skip("The example has no position control.")

    env_name = conf["experiment"]["env_params"]["env_name"].replace("Mjx", "")
    env = LocoEnv.registered_envs[env_name](headless=True, **control)
    env.reset(jax.random.PRNGKey(0))
    env.step(np.zeros(env.info.action_space.shape))
    assert np.isfinite(env._data.qpos).all()
