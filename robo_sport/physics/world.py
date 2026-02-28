"""Arena: Box2D world with ground, walls, and robot spawning."""

from __future__ import annotations

from typing import Any

from Box2D import b2World, b2PolygonShape, b2_staticBody

from robo_sport.physics.contact_listener import FightContactListener
from robo_sport.physics.robot_body import (
    CAT_GROUND,
    CAT_ROBOT1,
    CAT_ROBOT2,
    RobotBody,
)
from robo_sport.utils.config import load_arena_config, load_robot_config


class Arena:
    """Physics world with floor, walls, and up to two robots."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.cfg = config or load_arena_config()
        self.robot_cfg = load_robot_config()
        ac = self.cfg["arena"]
        pc = self.cfg["physics"]

        # Contact listener
        self.contact_listener = FightContactListener()

        # Box2D world
        self.world = b2World(
            gravity=tuple(pc["gravity"]),
            contactListener=self.contact_listener,
        )

        self.time_step: float = pc["time_step"]
        self.vel_iters: int = pc["velocity_iterations"]
        self.pos_iters: int = pc["position_iterations"]

        # ── Static bodies: floor + walls ──────────────────────────
        floor_y = ac["floor_y"]
        wall_t = ac["wall_thickness"]
        width = ac["width"]
        height = ac["height"]

        # Floor
        self.ground = self.world.CreateStaticBody(
            position=(width / 2, floor_y - wall_t / 2),
            shapes=b2PolygonShape(box=(width / 2 + wall_t, wall_t / 2)),
        )
        self.ground.userData = None  # signals "ground" in contact listener
        for fix in self.ground.fixtures:
            fix.filterData.categoryBits = CAT_GROUND
            fix.filterData.maskBits = 0xFFFF
            fix.friction = pc["friction"]
            fix.restitution = pc["restitution"]

        # Left wall
        self.wall_L = self.world.CreateStaticBody(
            position=(-wall_t / 2, height / 2),
            shapes=b2PolygonShape(box=(wall_t / 2, height)),
        )
        self.wall_L.userData = None
        for fix in self.wall_L.fixtures:
            fix.filterData.categoryBits = CAT_GROUND
            fix.filterData.maskBits = 0xFFFF

        # Right wall
        self.wall_R = self.world.CreateStaticBody(
            position=(width + wall_t / 2, height / 2),
            shapes=b2PolygonShape(box=(wall_t / 2, height)),
        )
        self.wall_R.userData = None
        for fix in self.wall_R.fixtures:
            fix.filterData.categoryBits = CAT_GROUND
            fix.filterData.maskBits = 0xFFFF

        # Robots (created on demand)
        self.robot1: RobotBody | None = None
        self.robot2: RobotBody | None = None

    # ── Robot creation ────────────────────────────────────────────

    def create_robot(
        self,
        robot_id: int,
        x: float | None = None,
        y: float | None = None,
        facing_right: bool = True,
    ) -> RobotBody:
        """Spawn a robot at the given position."""
        sp = self.cfg["spawn"]
        if x is None:
            x = sp["robot1_x"] if robot_id == 0 else sp["robot2_x"]
        if y is None:
            y = sp["robot_y"]

        cat = CAT_ROBOT1 if robot_id == 0 else CAT_ROBOT2
        # Robots collide with ground and the other robot, but not themselves
        mask = CAT_GROUND | (CAT_ROBOT2 if robot_id == 0 else CAT_ROBOT1)

        robot = RobotBody(
            world=self.world,
            x=x,
            y=y,
            facing_right=facing_right,
            category_bits=cat,
            mask_bits=mask,
            robot_id=robot_id,
            config=self.robot_cfg,
        )

        self.contact_listener.robots[robot_id] = robot

        if robot_id == 0:
            self.robot1 = robot
        else:
            self.robot2 = robot

        return robot

    # ── Simulation step ───────────────────────────────────────────

    def step(self) -> None:
        """Advance the physics world by one time step."""
        self.world.Step(self.time_step, self.vel_iters, self.pos_iters)
        self.world.ClearForces()

    # ── Reset ─────────────────────────────────────────────────────

    def destroy_robots(self) -> None:
        """Remove robot references from the arena."""
        if self.robot1 is not None:
            self.robot1.destroy()
        if self.robot2 is not None:
            self.robot2.destroy()
        self.robot1 = None
        self.robot2 = None
        self.contact_listener.robots.clear()

    def destroy(self) -> None:
        """Full cleanup — release robot and world references.

        We intentionally avoid calling DestroyBody/DestroyJoint individually
        because Box2D's SWIG bindings on Windows can trigger heap corruption.
        The C++ b2World destructor handles all cleanup when the world object
        is garbage-collected.
        """
        self.destroy_robots()
        self.world = None
