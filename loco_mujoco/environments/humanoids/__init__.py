"""
Humanoid environments: humanoid robots and (musculo-)skeletal human models.

Importing this package registers all humanoid environments and their Mjx variants in
:class:`~loco_mujoco.environments.base.LocoEnv` (so that they can be created by name through the task factories)
and registers the ``LocoMujoco`` Gymnasium environment.
"""

from .atlas import Atlas
from .atlas_mjx import MjxAtlas
from .talos import Talos
from .talos_mjx import MjxTalos
from .unitreeH1 import UnitreeH1
from .unitreeH1_mjx import MjxUnitreeH1
from .unitreeH1v2 import UnitreeH1v2
from .unitreeH1v2_mjx import MjxUnitreeH1v2
from .unitreeG1 import UnitreeG1
from .myoskeleton import MyoSkeleton
from .myoskeleton_mjx import MjxMyoSkeleton
from .unitreeG1_mjx import MjxUnitreeG1
from .apptronik_apollo import Apollo
from .apptronik_apollo_mjx import MjxApollo
from .boostert1 import BoosterT1
from .boostert1_mjx import MjxBoosterT1
from .toddlerbot import ToddlerBot
from .toddlerbot_mjx import MjxToddlerBot
from .fourier_gr1t2 import FourierGR1T2
from .fourier_gr1t2_mjx import MjxFourierGR1T2
from .adam_lite import AdamLite
from .adam_lite_mjx import MjxAdamLite
from .skeletons import (SkeletonTorque, MjxSkeletonTorque, HumanoidTorque, SkeletonMuscle, MjxSkeletonMuscle,
                        HumanoidMuscle)


# register environments in mushroom
Atlas.register()
MjxAtlas.register()
Talos.register()
MjxTalos.register()
UnitreeH1.register()
MjxUnitreeH1.register()
UnitreeH1v2.register()
MjxUnitreeH1v2.register()
UnitreeG1.register()
MjxUnitreeG1.register()
Apollo.register()
MjxApollo.register()
BoosterT1.register()
MjxBoosterT1.register()
ToddlerBot.register()
MjxToddlerBot.register()
FourierGR1T2.register()
MjxFourierGR1T2.register()
AdamLite.register()
MjxAdamLite.register()
SkeletonTorque.register()
MjxSkeletonTorque.register()
SkeletonMuscle.register()
MjxSkeletonMuscle.register()
MyoSkeleton.register()
MjxMyoSkeleton.register()

# compatability with old names
HumanoidTorque.register()
HumanoidMuscle.register()

from gymnasium import register

# register gymnasium wrapper environment
register("LocoMujoco",
         entry_point="loco_mujoco.core.wrappers.gymnasium:GymnasiumWrapper"
         )
