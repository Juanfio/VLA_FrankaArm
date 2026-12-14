import pybullet as p
import pybullet_data
import numpy as np


PANDA_ARM_JOINTS = [0, 1, 2, 3, 4, 5, 6]
PANDA_FINGER_JOINTS = [9, 10]
HOME_POSITIONS = [0, -0.785, 0, -2.356, 0, 1.571, 0.785]  # gripper above the workspace, pointing down
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0
# Action layout of stanford_hydra (the pretraining data): 3x EEF position delta (m), 3x EEF orientation delta as
# euler angles (rad), 1x close gripper (1 closes, 0 opens). Preprocessing drops the gripper (the last entry).
ACTION_DIM = 7


class MiniArmEnv():
    """
    PyBullet reach task: a fixed Franka Panda moves its fingertips (link panda_grasptarget) to a green sphere. The
    interface follows the stanford_hydra data the model is pretrained on: 7-D end-effector delta actions (see
    ACTION_DIM) applied at control_hz (10 Hz, as Hydra), and a static third-person RGB camera with Hydra's frame size
    (320 x 240), which preprocessing resizes to 224 x 224 like the OXE frames.

        Args:
            max_steps: int
                steps per episode before it ends without success.
            image_width: int
                camera image width in pixels.
            image_height: int
                camera image height in pixels.
            render: bool
                open the PyBullet GUI (needs a display); False renders off-screen (p.DIRECT), e.g. on a cluster.
            control_hz: int
                control steps per simulated second; each step runs physics_hz / control_hz physics steps.
            success_threshold: float
                fingertip-to-sphere-centre distance (m) that counts as reached.
            sphere_radius: float
                radius (m) of the target sphere (visual only: the fingers can reach its centre).
            seed: int | None
                seed of the sphere placement.

        Attributes:
            client: int
                PyBullet physics client id.
            robotId, sphereId: int
                body ids of the robot and the sphere.
            end_effector: int
                link index of panda_grasptarget (the point between the fingertips).
            sphere_pos: np.ndarray
                (3,) sphere centre of the current episode.
            home_orn: tuple
                end-effector orientation (quaternion) at the home pose.
            rng: np.random.Generator
                random generator for the sphere placement.

    Example:
        env = MiniArmEnv()
        obs = env.reset()
        action = np.zeros(ACTION_DIM); action[2] = 0.01   # 1 cm up, no rotation, gripper open
        obs, reward, done, info = env.step(action)
    """

    PHYSICS_HZ = 240
    # sphere centres are drawn uniformly in this box (m, robot base frame), in front of the robot and in view
    SPHERE_LOW = np.array([0.35, -0.30, 0.10])
    SPHERE_HIGH = np.array([0.65, 0.30, 0.50])
    MIN_START_DISTANCE = 0.15  # (m) between the fingertips at home and the sphere, so every episode has steps

    def __init__(self, max_steps: int = 200, image_width: int = 320, image_height: int = 240, render: bool = False,
                 control_hz: int = 10, success_threshold: float = 0.02, sphere_radius: float = 0.04,
                 seed: int | None = None):
        if self.PHYSICS_HZ % control_hz:
            raise ValueError(f"control_hz must divide {self.PHYSICS_HZ}, got {control_hz}")
        self.max_steps = max_steps
        self.substeps = self.PHYSICS_HZ // control_hz
        self.success_threshold = success_threshold
        self.sphere_radius = sphere_radius
        self.image_width, self.image_height = image_width, image_height
        self.rng = np.random.default_rng(seed)
        self._step_count = 0

        self.client = p.connect(p.GUI if render else p.DIRECT)
        self._load_scene()
        self.end_effector = self._get_link_index("panda_grasptarget")
        self._view_mat, self._proj_mat = self._camera_matrices()
        self._set_home()
        self.home_orn = self._get_ee_pose()[1]
        self._target_orn = self.home_orn

    def reset(self):
        """
        Starts an episode: arm at the home pose, gripper open, sphere at a new random position.

            Returns:
                obs: dict
                    observation (see _get_obs).
        """
        self._step_count = 0
        self._set_home()
        self._target_orn = self.home_orn
        home_pos = self._get_ee_pose()[0]
        while True:  # rejection sampling: not too close to the start
            self.sphere_pos = self.rng.uniform(self.SPHERE_LOW, self.SPHERE_HIGH)
            if np.linalg.norm(self.sphere_pos - home_pos) >= self.MIN_START_DISTANCE:
                break
        p.resetBasePositionAndOrientation(self.sphereId, self.sphere_pos.tolist(), [0, 0, 0, 1],
                                          physicsClientId=self.client)
        return self._get_obs()

    def step(self, action):
        """
        Applies one 7-D delta action and simulates one control period.

            Args:
                action: np.ndarray
                    (7,) [dx, dy, dz (m), droll, dpitch, dyaw (rad), close gripper] (see ACTION_DIM).

            Returns:
                obs: dict
                    observation after the step (see _get_obs).
                reward: float
                    minus the fingertip-to-sphere distance (m).
                done: bool
                    sphere reached or max_steps steps taken.
                info: dict
                    "step" (steps so far), "success" (sphere reached), "distance" (m).
        """
        self._apply_action(np.asarray(action, dtype=np.float64))
        for _ in range(self.substeps):
            p.stepSimulation(physicsClientId=self.client)
        self._step_count += 1

        obs = self._get_obs()
        distance = self._distance_to_sphere()
        success = distance < self.success_threshold
        done = success or self._step_count >= self.max_steps
        return obs, -distance, done, {"step": self._step_count, "success": success, "distance": distance}

    def close(self):
        """
        Disconnects the PyBullet client.

            Returns:
                None
        """
        p.disconnect(self.client)

    # ── scene loading ────────────────────────────────────────────────────────
    def _load_scene(self):
        """
        Loads the plane, the fixed Franka arm and a visual-only green sphere (no collision shape).

            Returns:
                None (sets robotId, sphereId and sphere_pos).
        """
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1 / self.PHYSICS_HZ, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.robotId = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, 0], useFixedBase=True,
                                  physicsClientId=self.client)
        visual_shape = p.createVisualShape(shapeType=p.GEOM_SPHERE, radius=self.sphere_radius,
                                           rgbaColor=[0, 1, 0, 1], physicsClientId=self.client)
        self.sphereId = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=visual_shape,
                                          basePosition=[0.5, 0, 0.3], physicsClientId=self.client)
        self.sphere_pos = np.array([0.5, 0, 0.3])

    def _set_home(self):
        """
        Puts the joints at the home pose (gripper open) and makes the motors hold it.

            Returns:
                None
        """
        for j, angle in zip(PANDA_ARM_JOINTS, HOME_POSITIONS):
            p.resetJointState(self.robotId, j, angle, targetVelocity=0, physicsClientId=self.client)
        for j in PANDA_FINGER_JOINTS:
            p.resetJointState(self.robotId, j, FINGER_OPEN, targetVelocity=0, physicsClientId=self.client)
        self._set_motor_targets(HOME_POSITIONS, FINGER_OPEN)

    def _set_motor_targets(self, arm_angles, finger_pos):
        """
        Position-control targets of the 7 arm joints and the 2 finger joints.

            Args:
                arm_angles: list[float]
                    7 arm joint angles (rad).
                finger_pos: float
                    opening of each finger (m), FINGER_OPEN or FINGER_CLOSED.

            Returns:
                None
        """
        joints = PANDA_ARM_JOINTS + PANDA_FINGER_JOINTS
        p.setJointMotorControlArray(bodyIndex=self.robotId, jointIndices=joints, controlMode=p.POSITION_CONTROL,
                                    targetPositions=list(arm_angles) + [finger_pos] * 2,
                                    forces=[500] * len(joints), physicsClientId=self.client)

    # ── action application ───────────────────────────────────────────────────
    def _apply_action(self, action):
        """
        Turns a delta action into joint targets: the position delta is added to the current fingertip position, the
        orientation delta rotates the commanded orientation (kept by the env, so zero deltas hold it without drift),
        and inverse kinematics solves for both.

            Args:
                action: np.ndarray
                    (7,) delta action (see step).
        """
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"action must have shape ({ACTION_DIM},), got {action.shape}")
        ee_pos, _ = self._get_ee_pose()
        target_pos = ee_pos + action[:3]
        delta_orn = p.getQuaternionFromEuler(action[3:6].tolist())
        self._target_orn = p.multiplyTransforms([0, 0, 0], delta_orn, [0, 0, 0], self._target_orn)[1]
        joint_angles = p.calculateInverseKinematics(
            bodyUniqueId=self.robotId, endEffectorLinkIndex=self.end_effector,
            targetPosition=target_pos.tolist(), targetOrientation=self._target_orn,
            maxNumIterations=200, residualThreshold=1e-6, physicsClientId=self.client)
        self._set_motor_targets(joint_angles[:len(PANDA_ARM_JOINTS)],
                                FINGER_CLOSED if action[6] > 0.5 else FINGER_OPEN)

    # ── observations ─────────────────────────────────────────────────────────
    def _get_obs(self):
        """
        Current observation.

            Returns:
                obs: dict
                    "rgb" (H, W, 3) uint8 camera image, "depth" (H, W, 1) float32 depth buffer, "proprio" (21,)
                    float32 (joint angles, joint velocities, fingertip position, orientation quaternion), "ee_pos"
                    (3,), "ee_orn" (4,) quaternion, "sphere_pos" (3,).
        """
        rgb_arr, depth_arr = self._render_camera()
        ee_pos, ee_orn = self._get_ee_pose()
        return {"rgb": rgb_arr, "depth": depth_arr, "proprio": self._get_proprio(), "ee_pos": ee_pos,
                "ee_orn": np.array(ee_orn), "sphere_pos": self.sphere_pos.copy()}

    def _camera_matrices(self):
        """
        Static third-person camera in front of the robot, facing the workspace (as Hydra's scene camera).

            Returns:
                view_mat: list[float]
                    4x4 view matrix (flattened).
                proj_mat: list[float]
                    4x4 projection matrix (flattened), aspect image_width / image_height.
        """
        view_mat = p.computeViewMatrix(cameraEyePosition=[1.35, -0.7, 0.95], cameraTargetPosition=[0.3, 0.0, 0.35],
                                       cameraUpVector=[0, 0, 1], physicsClientId=self.client)
        proj_mat = p.computeProjectionMatrixFOV(fov=55, aspect=self.image_width / self.image_height, nearVal=0.1,
                                                farVal=10, physicsClientId=self.client)
        return view_mat, proj_mat

    def _render_camera(self):
        """
        Renders the camera off-screen (TinyRenderer, also without a display).

            Returns:
                rgb_arr: np.ndarray
                    (image_height, image_width, 3) uint8 RGB image.
                depth_arr: np.ndarray
                    (image_height, image_width, 1) float32 depth buffer.
        """
        _, _, rgb, depth, _ = p.getCameraImage(width=self.image_width, height=self.image_height,
                                               viewMatrix=self._view_mat, projectionMatrix=self._proj_mat,
                                               renderer=p.ER_TINY_RENDERER, physicsClientId=self.client)
        rgb_arr = np.asarray(rgb, dtype=np.uint8).reshape(self.image_height, self.image_width, 4)[:, :, :3]
        depth_arr = np.asarray(depth, dtype=np.float32).reshape(self.image_height, self.image_width, 1)
        return rgb_arr, depth_arr

    def _get_proprio(self) -> np.ndarray:
        """
        Proprioception of the arm.

            Returns:
                proprio: np.ndarray
                    (21,) float32: joint angles (7), joint velocities (7), fingertip position (3), orientation
                    quaternion (4).
        """
        joint_states = p.getJointStates(self.robotId, PANDA_ARM_JOINTS, physicsClientId=self.client)
        q = np.array([s[0] for s in joint_states], dtype=np.float32)
        dq = np.array([s[1] for s in joint_states], dtype=np.float32)
        ee_pos, ee_orn = self._get_ee_pose()
        return np.concatenate([q, dq, ee_pos, ee_orn]).astype(np.float32)

    def _get_ee_pose(self):
        """
        Pose of the fingertips (link panda_grasptarget) in the world frame.

            Returns:
                ee_pos: np.ndarray
                    (3,) position (m).
                ee_orn: tuple
                    orientation quaternion (x, y, z, w).
        """
        state = p.getLinkState(self.robotId, self.end_effector, computeForwardKinematics=True,
                               physicsClientId=self.client)
        return np.array(state[4]), state[5]

    def _distance_to_sphere(self) -> float:
        """
        Distance between the fingertips and the sphere centre.

            Returns:
                distance: float
                    distance (m).
        """
        return float(np.linalg.norm(self._get_ee_pose()[0] - self.sphere_pos))

    def _get_link_index(self, link_name: str) -> int:
        """
        Index of a robot link (a joint's child link has the joint's index).

            Args:
                link_name: str
                    URDF link name, e.g. "panda_grasptarget".

            Returns:
                index: int
                    link index.
        """
        for i in range(p.getNumJoints(self.robotId, physicsClientId=self.client)):
            if p.getJointInfo(self.robotId, i, physicsClientId=self.client)[12].decode("utf-8") == link_name:
                return i
        raise ValueError(f"Link {link_name!r} not found")
