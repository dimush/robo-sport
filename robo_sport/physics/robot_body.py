"""Robot body: 10-segment anthropomorphic rigid body built with Box2D.

Segments (10):
    head, torso,
    upper_arm_L, upper_arm_R, forearm_L, forearm_R,
    thigh_L, thigh_R, shin_L, shin_R

Joints (9):
    neck, shoulder_L, shoulder_R, elbow_L, elbow_R,
    hip_L, hip_R, knee_L, knee_R

Each joint has a motor whose speed is set by the agent's action vector.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from Box2D import (
    b2CircleShape,
    b2FixtureDef,
    b2PolygonShape,
    b2RevoluteJointDef,
    b2World,
)

from robo_sport.utils.config import deg2rad, load_robot_config

# Category bits for collision filtering
CAT_ROBOT1 = 0x0002
CAT_ROBOT2 = 0x0004
CAT_GROUND = 0x0008

JOINT_NAMES = [
    "neck",
    "shoulder_L",
    "shoulder_R",
    "elbow_L",
    "elbow_R",
    "hip_L",
    "hip_R",
    "knee_L",
    "knee_R",
]

NUM_JOINTS = len(JOINT_NAMES)  # 9


class RobotBody:
    """Anthropomorphic robot built from Box2D bodies and revolute joints."""

    def __init__(
        self,
        world: b2World,
        x: float,
        y: float,
        facing_right: bool = True,
        category_bits: int = CAT_ROBOT1,
        mask_bits: int = 0xFFFF,
        robot_id: int = 0,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.world = world
        self.robot_id = robot_id
        self.facing_right = facing_right
        self.cfg = config or load_robot_config()

        seg = self.cfg["segments"]
        jcfg = self.cfg["joints"]

        self.hp: float = float(self.cfg["hp"])
        self.max_hp: float = self.hp
        self.motor_speed_scale: float = float(self.cfg["motor_speed_scale"])
        self.punch_base_damage: float = float(self.cfg["punch_base_damage"])
        self.punch_velocity_scale: float = float(self.cfg["punch_velocity_scale"])

        # Direction multiplier (mirrors joints for left-facing robot)
        d = 1.0 if facing_right else -1.0

        # ── Helper to make a fixture def ──────────────────────────
        def _fix(shape, density, is_fist=False):
            fd = b2FixtureDef(
                shape=shape,
                density=density,
                friction=0.6,
                restitution=0.05,
                filter=b2FixtureDef.filter.__class__(
                    categoryBits=category_bits,
                    maskBits=mask_bits,
                ),
            )
            return fd

        # ── Create segments ───────────────────────────────────────
        torso_h = seg["torso"]["height"]
        torso_w = seg["torso"]["width"]

        # Torso — center of the robot
        self.torso = world.CreateDynamicBody(position=(x, y))
        self.torso.CreateFixture(
            _fix(
                b2PolygonShape(box=(torso_w / 2, torso_h / 2)),
                seg["torso"]["density"],
            )
        )
        self.torso.userData = {"robot_id": robot_id, "part": "torso"}

        # Head — on top of torso
        head_r = seg["head"]["radius"]
        head_y = y + torso_h / 2 + head_r
        self.head = world.CreateDynamicBody(position=(x, head_y))
        self.head.CreateFixture(
            _fix(b2CircleShape(radius=head_r), seg["head"]["density"])
        )
        self.head.userData = {"robot_id": robot_id, "part": "head"}

        # ── Arms ──────────────────────────────────────────────────
        ua_h = seg["upper_arm"]["height"]
        ua_w = seg["upper_arm"]["width"]
        fa_h = seg["forearm"]["height"]
        fa_w = seg["forearm"]["width"]

        shoulder_y = y + torso_h / 2 - 0.05

        # Upper arms hang from shoulders
        def _make_arm(side_sign: float, side_name: str):
            sx = x + side_sign * (torso_w / 2 + ua_w / 2) * 0.3
            ua = world.CreateDynamicBody(
                position=(sx, shoulder_y - ua_h / 2)
            )
            ua.CreateFixture(
                _fix(
                    b2PolygonShape(box=(ua_w / 2, ua_h / 2)),
                    seg["upper_arm"]["density"],
                )
            )
            ua.userData = {"robot_id": robot_id, "part": f"upper_arm_{side_name}"}

            fa = world.CreateDynamicBody(
                position=(sx, shoulder_y - ua_h - fa_h / 2)
            )
            fa.CreateFixture(
                _fix(
                    b2PolygonShape(box=(fa_w / 2, fa_h / 2)),
                    seg["forearm"]["density"],
                )
            )
            fa.userData = {
                "robot_id": robot_id,
                "part": f"forearm_{side_name}",
                "is_fist": True,
            }
            return ua, fa, (sx, shoulder_y), (sx, shoulder_y - ua_h)

        self.upper_arm_L, self.forearm_L, sh_L, el_L = _make_arm(-1.0, "L")
        self.upper_arm_R, self.forearm_R, sh_R, el_R = _make_arm(1.0, "R")

        # ── Legs ──────────────────────────────────────────────────
        th_h = seg["thigh"]["height"]
        th_w = seg["thigh"]["width"]
        sn_h = seg["shin"]["height"]
        sn_w = seg["shin"]["width"]

        hip_y = y - torso_h / 2

        def _make_leg(side_sign: float, side_name: str):
            lx = x + side_sign * torso_w / 4
            th = world.CreateDynamicBody(
                position=(lx, hip_y - th_h / 2)
            )
            th.CreateFixture(
                _fix(
                    b2PolygonShape(box=(th_w / 2, th_h / 2)),
                    seg["thigh"]["density"],
                )
            )
            th.userData = {"robot_id": robot_id, "part": f"thigh_{side_name}"}

            sn = world.CreateDynamicBody(
                position=(lx, hip_y - th_h - sn_h / 2)
            )
            sn.CreateFixture(
                _fix(
                    b2PolygonShape(box=(sn_w / 2, sn_h / 2)),
                    seg["shin"]["density"],
                )
            )
            sn.userData = {"robot_id": robot_id, "part": f"shin_{side_name}"}
            return th, sn, (lx, hip_y), (lx, hip_y - th_h)

        self.thigh_L, self.shin_L, hp_L, kn_L = _make_leg(-1.0, "L")
        self.thigh_R, self.shin_R, hp_R, kn_R = _make_leg(1.0, "R")

        # Collect all bodies for easy iteration
        self.bodies = [
            self.head,
            self.torso,
            self.upper_arm_L,
            self.upper_arm_R,
            self.forearm_L,
            self.forearm_R,
            self.thigh_L,
            self.thigh_R,
            self.shin_L,
            self.shin_R,
        ]

        # ── Create joints ─────────────────────────────────────────
        self.joints: dict[str, Any] = {}

        def _revolute(bodyA, bodyB, anchor, jname):
            jc = jcfg[jname]
            la = deg2rad(jc["lower_angle"])
            ua_angle = deg2rad(jc["upper_angle"])
            jdef = b2RevoluteJointDef(
                bodyA=bodyA,
                bodyB=bodyB,
                anchor=anchor,
                lowerAngle=la,
                upperAngle=ua_angle,
                enableLimit=True,
                enableMotor=True,
                maxMotorTorque=jc["max_torque"],
                motorSpeed=0.0,
            )
            return world.CreateJoint(jdef)

        # Neck
        self.joints["neck"] = _revolute(
            self.torso, self.head, (x, y + torso_h / 2), "neck"
        )

        # Shoulders
        self.joints["shoulder_L"] = _revolute(
            self.torso, self.upper_arm_L, sh_L, "shoulder"
        )
        self.joints["shoulder_R"] = _revolute(
            self.torso, self.upper_arm_R, sh_R, "shoulder"
        )

        # Elbows
        self.joints["elbow_L"] = _revolute(
            self.upper_arm_L, self.forearm_L, el_L, "elbow"
        )
        self.joints["elbow_R"] = _revolute(
            self.upper_arm_R, self.forearm_R, el_R, "elbow"
        )

        # Hips
        self.joints["hip_L"] = _revolute(
            self.torso, self.thigh_L, hp_L, "hip"
        )
        self.joints["hip_R"] = _revolute(
            self.torso, self.thigh_R, hp_R, "hip"
        )

        # Knees
        self.joints["knee_L"] = _revolute(
            self.thigh_L, self.shin_L, kn_L, "knee"
        )
        self.joints["knee_R"] = _revolute(
            self.thigh_R, self.shin_R, kn_R, "knee"
        )

        # Joint order matching JOINT_NAMES for action mapping
        self.joint_list = [self.joints[name] for name in JOINT_NAMES]

        # Ground contact tracking (set by ContactListener)
        self.ground_contacts: dict[str, bool] = {
            "shin_L": False,
            "shin_R": False,
            "head": False,
            "torso": False,
        }

        # Hit tracking (reset each step)
        self.hits_received: list[float] = []
        self.hits_landed: list[float] = []

    # ── Actions ───────────────────────────────────────────────────

    def apply_action(self, action: np.ndarray) -> None:
        """Set motor speeds from a [-1, 1] action vector of length NUM_JOINTS."""
        assert len(action) == NUM_JOINTS, f"Expected {NUM_JOINTS} actions, got {len(action)}"
        for joint, a in zip(self.joint_list, action):
            joint.motorSpeed = float(a) * self.motor_speed_scale

    # ── Observations ──────────────────────────────────────────────

    def get_observation(self) -> np.ndarray:
        """Return observation vector (26-dimensional).

        Layout:
            [0:2]   torso position (x, y)
            [2:4]   torso linear velocity (vx, vy)
            [4]     torso angle
            [5]     torso angular velocity
            [6:15]  joint angles (9)
            [15:24] joint angular speeds (9)
            [24]    left shin ground contact (0/1)
            [25]    right shin ground contact (0/1)
        """
        pos = self.torso.position
        vel = self.torso.linearVelocity

        joint_angles = np.array(
            [j.angle for j in self.joint_list], dtype=np.float32
        )
        joint_speeds = np.array(
            [j.speed for j in self.joint_list], dtype=np.float32
        )

        obs = np.array(
            [
                pos.x,
                pos.y,
                vel.x,
                vel.y,
                self.torso.angle,
                self.torso.angularVelocity,
            ]
            + joint_angles.tolist()
            + joint_speeds.tolist()
            + [
                float(self.ground_contacts.get("shin_L", False)),
                float(self.ground_contacts.get("shin_R", False)),
            ],
            dtype=np.float32,
        )
        return obs  # shape (26,)

    OBS_SIZE = 26

    # ── State queries ─────────────────────────────────────────────

    def is_fallen(self) -> bool:
        """Return True if head or torso is touching the ground."""
        return self.ground_contacts.get("head", False) or self.ground_contacts.get(
            "torso", False
        )

    def get_torso_angle(self) -> float:
        return self.torso.angle

    def get_torso_position(self) -> tuple[float, float]:
        p = self.torso.position
        return (p.x, p.y)

    def get_torso_velocity(self) -> tuple[float, float]:
        v = self.torso.linearVelocity
        return (v.x, v.y)

    def apply_damage(self, damage: float) -> None:
        self.hp = max(0.0, self.hp - damage)

    def is_knocked_out(self) -> bool:
        return self.hp <= 0.0

    def reset_step_hits(self) -> None:
        """Call at the beginning of each step."""
        self.hits_received.clear()
        self.hits_landed.clear()

    # ── Cleanup ───────────────────────────────────────────────────

    def destroy(self) -> None:
        """Remove all bodies and joints from the world."""
        for name in list(self.joints.keys()):
            try:
                self.world.DestroyJoint(self.joints[name])
            except Exception:
                pass
        self.joints.clear()

        for body in self.bodies:
            try:
                self.world.DestroyBody(body)
            except Exception:
                pass
        self.bodies.clear()
