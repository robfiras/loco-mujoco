"""
Environment of the PNDbotics Adam Lite humanoid robot (CPU/MuJoCo version).
"""

from typing import Union, List, Tuple
import mujoco
from mujoco import MjSpec

from loco_mujoco.core import ObservationType, Observation
from loco_mujoco.environments.humanoids.base_robot_humanoid import BaseRobotHumanoid
from loco_mujoco.core.utils import info_property


class AdamLite(BaseRobotHumanoid):

    """
    Environment of the PNDbotics Adam Lite humanoid robot.

    Description
    -----------

    MuJoCo environment of the Adam Lite, a full-size humanoid robot by PNDbotics. This class uses the CPU (MuJoCo)
    backend; :class:`~loco_mujoco.environments.humanoids.adam_lite_mjx.MjxAdamLite` is its Mjx counterpart.

    The model (``pndbotics_adam_lite/adam_lite.xml``) comes from MuJoCo Menagerie. It has a floating base and
    25 actuated joints: six joints per leg, three waist joints and five joints per arm (three shoulder joints, the
    elbow and the wrist yaw joint). The head is fixed to the torso, and the arms end in a ball instead of a hand.
    Armature and damping of the arm joints are those that PNDbotics publishes for the Adam SP, because the original
    model has none.

    By default, the observation has 61 dimensions: the height and the orientation quaternion of the floating base (its
    horizontal position is left out), the 25 joint positions, the 6D velocity of the floating base and the 25 joint
    velocities. The action has 25 dimensions, one per motor, each in ``[-1, 1]``. The default control function
    (``DefaultControl``) rescales it to the control range of the motors. Both spaces are listed below and can be
    changed with the constructor arguments ``observation_spec`` and ``actuation_spec``.

    Default Observation Space
    -------------------------
    ============ ====================== ================ ==================================== ============================== ===
    Index in Obs Name                   ObservationType  Min                                  Max                            Dim
    ============ ====================== ================ ==================================== ============================== ===
    0 - 4        q_root                 FreeJointPosNoXY [-inf, -inf, -inf, -inf, -inf]       [inf, inf, inf, inf, inf]      5
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    5            q_hipPitch_Left        JointPos         [-2.09]                              [2.09]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    6            q_hipRoll_Left         JointPos         [-0.78]                              [1.57]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    7            q_hipYaw_Left          JointPos         [-0.78]                              [0.78]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    8            q_kneePitch_Left       JointPos         [-0.09]                              [2.4]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    9            q_anklePitch_Left      JointPos         [-1.0]                               [0.35]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    10           q_ankleRoll_Left       JointPos         [-0.35]                              [0.35]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    11           q_hipPitch_Right       JointPos         [-2.09]                              [2.09]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    12           q_hipRoll_Right        JointPos         [-1.57]                              [0.78]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    13           q_hipYaw_Right         JointPos         [-0.78]                              [0.78]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    14           q_kneePitch_Right      JointPos         [-0.09]                              [2.4]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    15           q_anklePitch_Right     JointPos         [-1.0]                               [0.35]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    16           q_ankleRoll_Right      JointPos         [-0.35]                              [0.35]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    17           q_waistRoll            JointPos         [-0.52]                              [0.52]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    18           q_waistPitch           JointPos         [-0.78]                              [0.78]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    19           q_waistYaw             JointPos         [-0.78]                              [0.78]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    20           q_shoulderPitch_Left   JointPos         [-2.7]                               [1.0]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    21           q_shoulderRoll_Left    JointPos         [-0.3]                               [3.14]                         1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    22           q_shoulderYaw_Left     JointPos         [-1.6]                               [1.6]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    23           q_elbow_Left           JointPos         [-2.0]                               [0.0]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    24           q_wristYaw_Left        JointPos         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    25           q_shoulderPitch_Right  JointPos         [-2.7]                               [1.1]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    26           q_shoulderRoll_Right   JointPos         [-3.14]                              [0.3]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    27           q_shoulderYaw_Right    JointPos         [-1.6]                               [1.6]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    28           q_elbow_Right          JointPos         [-2.0]                               [0.0]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    29           q_wristYaw_Right       JointPos         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    30 - 35      dq_root                FreeJointVel     [-inf, -inf, -inf, -inf, -inf, -inf] [inf, inf, inf, inf, inf, inf] 6
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    36           dq_hipPitch_Left       JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    37           dq_hipRoll_Left        JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    38           dq_hipYaw_Left         JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    39           dq_kneePitch_Left      JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    40           dq_anklePitch_Left     JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    41           dq_ankleRoll_Left      JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    42           dq_hipPitch_Right      JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    43           dq_hipRoll_Right       JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    44           dq_hipYaw_Right        JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    45           dq_kneePitch_Right     JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    46           dq_anklePitch_Right    JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    47           dq_ankleRoll_Right     JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    48           dq_waistRoll           JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    49           dq_waistPitch          JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    50           dq_waistYaw            JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    51           dq_shoulderPitch_Left  JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    52           dq_shoulderRoll_Left   JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    53           dq_shoulderYaw_Left    JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    54           dq_elbow_Left          JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    55           dq_wristYaw_Left       JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    56           dq_shoulderPitch_Right JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    57           dq_shoulderRoll_Right  JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    58           dq_shoulderYaw_Right   JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    59           dq_elbow_Right         JointVel         [-inf]                               [inf]                          1
    ------------ ---------------------- ---------------- ------------------------------------ ------------------------------ ---
    60           dq_wristYaw_Right      JointVel         [-inf]                               [inf]                          1
    ============ ====================== ================ ==================================== ============================== ===

    Default Action Space
    --------------------

    Control function type: **DefaultControl**

    See control function interface for more details.

    =============== ==== ===
    Index in Action Min  Max
    =============== ==== ===
    0               -1.0 1.0
    --------------- ---- ---
    1               -1.0 1.0
    --------------- ---- ---
    2               -1.0 1.0
    --------------- ---- ---
    3               -1.0 1.0
    --------------- ---- ---
    4               -1.0 1.0
    --------------- ---- ---
    5               -1.0 1.0
    --------------- ---- ---
    6               -1.0 1.0
    --------------- ---- ---
    7               -1.0 1.0
    --------------- ---- ---
    8               -1.0 1.0
    --------------- ---- ---
    9               -1.0 1.0
    --------------- ---- ---
    10              -1.0 1.0
    --------------- ---- ---
    11              -1.0 1.0
    --------------- ---- ---
    12              -1.0 1.0
    --------------- ---- ---
    13              -1.0 1.0
    --------------- ---- ---
    14              -1.0 1.0
    --------------- ---- ---
    15              -1.0 1.0
    --------------- ---- ---
    16              -1.0 1.0
    --------------- ---- ---
    17              -1.0 1.0
    --------------- ---- ---
    18              -1.0 1.0
    --------------- ---- ---
    19              -1.0 1.0
    --------------- ---- ---
    20              -1.0 1.0
    --------------- ---- ---
    21              -1.0 1.0
    --------------- ---- ---
    22              -1.0 1.0
    --------------- ---- ---
    23              -1.0 1.0
    --------------- ---- ---
    24              -1.0 1.0
    =============== ==== ===


    Methods
    ---------

    """

    mjx_enabled = False

    def __init__(self, spec: Union[str, MjSpec] = None,
                 observation_spec: List[Observation] = None,
                 actuation_spec: List[str] = None, **kwargs) -> None:
        """
        Constructor.

        Args:
            spec (Union[str, MjSpec], optional): Model of the robot, either the path to a MuJoCo XML file or an
                ``MjSpec`` object. If None, the default XML file is used (see :meth:`get_default_xml_file_path`).
            observation_spec (List[Observation], optional): Observations that make up the observation space, as
                :class:`~loco_mujoco.core.observations.base.Observation` objects or as dictionaries that are parsed
                with ``parse_observation_spec``. If None, the default observation space listed in the class docstring
                is used.
            actuation_spec (List[str], optional): Names of the actuators in the model that make up the action
                space. If None, the default action space listed in the class docstring is used.
            **kwargs: Additional arguments passed to :class:`~loco_mujoco.environments.base.LocoEnv`. The
                keyword ``mjx_reduced_contacts`` (bool, default True) is consumed here: if False, the Mjx version of
                this environment keeps the collision geoms of the model instead of the reduced set of contacts of
                ``_modify_spec_for_mjx``. It has no effect on the CPU version.

        """

        if spec is None:
            spec = self.get_default_xml_file_path()

        # load the model specification
        spec = mujoco.MjSpec.from_file(spec) if not isinstance(spec, MjSpec) else spec

        # get the observation and action specification
        if observation_spec is None:
            # get default
            observation_spec = self._get_observation_specification(spec)
        else:
            # parse
            observation_spec = self.parse_observation_spec(observation_spec)
        if actuation_spec is None:
            actuation_spec = self._get_action_specification(spec)

        # modify the specification if needed
        # mjx_reduced_contacts=False keeps the robot's own collision geoms on Mjx/MjWarp instead of the
        # simplified feet-only contacts of _modify_spec_for_mjx
        if kwargs.pop("mjx_reduced_contacts", True) and self.mjx_enabled:
            spec = self._modify_spec_for_mjx(spec)

        super().__init__(spec=spec, actuation_spec=actuation_spec, observation_spec=observation_spec, **kwargs)

    @staticmethod
    def _get_observation_specification(spec: MjSpec) -> List[Observation]:
        """
        Returns the default observation specification of the environment.

        The default observation consists of the height and orientation of the floating base, the joint positions,
        the velocity of the floating base and the joint velocities.

        Args:
            spec (MjSpec): Specification of the environment.

        Returns:
            List[Observation]: The list of default observations.

        """
        observation_spec = [
            # ------------- JOINT POS -------------
            ObservationType.FreeJointPosNoXY("q_root", xml_name="root"),
            ObservationType.JointPos("q_hipPitch_Left", xml_name="hipPitch_Left"),
            ObservationType.JointPos("q_hipRoll_Left", xml_name="hipRoll_Left"),
            ObservationType.JointPos("q_hipYaw_Left", xml_name="hipYaw_Left"),
            ObservationType.JointPos("q_kneePitch_Left", xml_name="kneePitch_Left"),
            ObservationType.JointPos("q_anklePitch_Left", xml_name="anklePitch_Left"),
            ObservationType.JointPos("q_ankleRoll_Left", xml_name="ankleRoll_Left"),
            ObservationType.JointPos("q_hipPitch_Right", xml_name="hipPitch_Right"),
            ObservationType.JointPos("q_hipRoll_Right", xml_name="hipRoll_Right"),
            ObservationType.JointPos("q_hipYaw_Right", xml_name="hipYaw_Right"),
            ObservationType.JointPos("q_kneePitch_Right", xml_name="kneePitch_Right"),
            ObservationType.JointPos("q_anklePitch_Right", xml_name="anklePitch_Right"),
            ObservationType.JointPos("q_ankleRoll_Right", xml_name="ankleRoll_Right"),
            ObservationType.JointPos("q_waistRoll", xml_name="waistRoll"),
            ObservationType.JointPos("q_waistPitch", xml_name="waistPitch"),
            ObservationType.JointPos("q_waistYaw", xml_name="waistYaw"),
            ObservationType.JointPos("q_shoulderPitch_Left", xml_name="shoulderPitch_Left"),
            ObservationType.JointPos("q_shoulderRoll_Left", xml_name="shoulderRoll_Left"),
            ObservationType.JointPos("q_shoulderYaw_Left", xml_name="shoulderYaw_Left"),
            ObservationType.JointPos("q_elbow_Left", xml_name="elbow_Left"),
            ObservationType.JointPos("q_wristYaw_Left", xml_name="wristYaw_Left"),
            ObservationType.JointPos("q_shoulderPitch_Right", xml_name="shoulderPitch_Right"),
            ObservationType.JointPos("q_shoulderRoll_Right", xml_name="shoulderRoll_Right"),
            ObservationType.JointPos("q_shoulderYaw_Right", xml_name="shoulderYaw_Right"),
            ObservationType.JointPos("q_elbow_Right", xml_name="elbow_Right"),
            ObservationType.JointPos("q_wristYaw_Right", xml_name="wristYaw_Right"),

            # ------------- JOINT VEL -------------
            ObservationType.FreeJointVel("dq_root", xml_name="root"),
            ObservationType.JointVel("dq_hipPitch_Left", xml_name="hipPitch_Left"),
            ObservationType.JointVel("dq_hipRoll_Left", xml_name="hipRoll_Left"),
            ObservationType.JointVel("dq_hipYaw_Left", xml_name="hipYaw_Left"),
            ObservationType.JointVel("dq_kneePitch_Left", xml_name="kneePitch_Left"),
            ObservationType.JointVel("dq_anklePitch_Left", xml_name="anklePitch_Left"),
            ObservationType.JointVel("dq_ankleRoll_Left", xml_name="ankleRoll_Left"),
            ObservationType.JointVel("dq_hipPitch_Right", xml_name="hipPitch_Right"),
            ObservationType.JointVel("dq_hipRoll_Right", xml_name="hipRoll_Right"),
            ObservationType.JointVel("dq_hipYaw_Right", xml_name="hipYaw_Right"),
            ObservationType.JointVel("dq_kneePitch_Right", xml_name="kneePitch_Right"),
            ObservationType.JointVel("dq_anklePitch_Right", xml_name="anklePitch_Right"),
            ObservationType.JointVel("dq_ankleRoll_Right", xml_name="ankleRoll_Right"),
            ObservationType.JointVel("dq_waistRoll", xml_name="waistRoll"),
            ObservationType.JointVel("dq_waistPitch", xml_name="waistPitch"),
            ObservationType.JointVel("dq_waistYaw", xml_name="waistYaw"),
            ObservationType.JointVel("dq_shoulderPitch_Left", xml_name="shoulderPitch_Left"),
            ObservationType.JointVel("dq_shoulderRoll_Left", xml_name="shoulderRoll_Left"),
            ObservationType.JointVel("dq_shoulderYaw_Left", xml_name="shoulderYaw_Left"),
            ObservationType.JointVel("dq_elbow_Left", xml_name="elbow_Left"),
            ObservationType.JointVel("dq_wristYaw_Left", xml_name="wristYaw_Left"),
            ObservationType.JointVel("dq_shoulderPitch_Right", xml_name="shoulderPitch_Right"),
            ObservationType.JointVel("dq_shoulderRoll_Right", xml_name="shoulderRoll_Right"),
            ObservationType.JointVel("dq_shoulderYaw_Right", xml_name="shoulderYaw_Right"),
            ObservationType.JointVel("dq_elbow_Right", xml_name="elbow_Right"),
            ObservationType.JointVel("dq_wristYaw_Right", xml_name="wristYaw_Right"),
        ]

        return observation_spec

    @staticmethod
    def _get_action_specification(spec: MjSpec) -> List[str]:
        """
        Returns the default action specification of the environment.

        Args:
            spec (MjSpec): Specification of the environment.

        Returns:
            List[str]: The names of the actuators that make up the default action space.

        """

        action_spec = [
            "hipPitch_Left",
            "hipRoll_Left",
            "hipYaw_Left",
            "kneePitch_Left",
            "anklePitch_Left",
            "ankleRoll_Left",
            "hipPitch_Right",
            "hipRoll_Right",
            "hipYaw_Right",
            "kneePitch_Right",
            "anklePitch_Right",
            "ankleRoll_Right",
            "waistRoll",
            "waistPitch",
            "waistYaw",
            "shoulderPitch_Left",
            "shoulderRoll_Left",
            "shoulderYaw_Left",
            "elbow_Left",
            "wristYaw_Left",
            "shoulderPitch_Right",
            "shoulderRoll_Right",
            "shoulderYaw_Right",
            "elbow_Right",
            "wristYaw_Right"
        ]

        return action_spec

    @classmethod
    def get_default_xml_file_path(cls) -> str:
        """
        Returns the default path to the XML file of the Adam Lite model.

        Returns:
            str: Path to the XML file.

        """
        return cls.get_model_path("pndbotics_adam_lite", "adam_lite.xml")

    @info_property
    def upper_body_xml_name(self) -> str:
        """
        Returns the name of the upper body (the torso link) in the XML file.

        Returns:
            str: Name of the upper body.

        """
        return "torso"

    @info_property
    def root_height_healthy_range(self) -> Tuple[float, float]:
        """
        Returns the range of root heights in which the robot is considered healthy.

        This is only used when the ``HeightBasedTerminalStateHandler`` is used.

        Returns:
            Tuple[float, float]: Minimum and maximum healthy height of the root in meters.

        """
        return (0.6, 1.5)
