"""Pygame-based 2D renderer for the arena and robots."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

try:
    import pygame
except ImportError:
    pygame = None  # type: ignore

from robo_sport.physics.robot_body import RobotBody
from robo_sport.physics.world import Arena
from robo_sport.utils.config import load_arena_config


class Renderer:
    """Real-time Pygame renderer for Box2D robot arena."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        if pygame is None:
            raise ImportError("pygame is required for rendering")

        self.cfg = config or load_arena_config()
        dc = self.cfg["display"]

        self.screen_w: int = dc["width"]
        self.screen_h: int = dc["height"]
        self.fps: int = dc["fps"]
        self.ppm: float = dc["pixels_per_meter"]
        self.bg_color = tuple(dc["background_color"])
        self.floor_color = tuple(dc["floor_color"])
        self.robot1_tint = tuple(dc["robot1_tint"])
        self.robot2_tint = tuple(dc["robot2_tint"])

        self.floor_y: float = self.cfg["arena"]["floor_y"]
        self.arena_w: float = self.cfg["arena"]["width"]

        pygame.init()
        self.screen = pygame.display.set_mode((self.screen_w, self.screen_h))
        pygame.display.set_caption("Robo-Sport: Robot Boxing")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.big_font = pygame.font.SysFont("consolas", 28, bold=True)

        # Camera: centered on arena
        self.cam_x: float = self.arena_w / 2
        self.cam_y: float = 2.5

    # ── Coordinate conversion ─────────────────────────────────────

    def world_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        """Convert Box2D world coords to screen pixel coords."""
        sx = int((wx - self.cam_x) * self.ppm + self.screen_w / 2)
        sy = int(self.screen_h / 2 - (wy - self.cam_y) * self.ppm)
        return sx, sy

    def scale(self, meters: float) -> int:
        return max(1, int(meters * self.ppm))

    # ── Main render ───────────────────────────────────────────────

    def render_frame(self, arena: Arena) -> None:
        """Draw one full frame."""
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        # Background
        self.screen.fill(self.bg_color)

        # Floor
        self._draw_floor()

        # Robots
        if arena.robot1 is not None:
            self._draw_robot(arena.robot1, self.robot1_tint)
        if arena.robot2 is not None:
            self._draw_robot(arena.robot2, self.robot2_tint)

        # HUD
        self._draw_hud(arena)

        pygame.display.flip()
        self.clock.tick(self.fps)

    # ── Drawing helpers ───────────────────────────────────────────

    def _draw_floor(self) -> None:
        """Draw the ground plane."""
        left = self.world_to_screen(0, self.floor_y)
        right = self.world_to_screen(self.arena_w, self.floor_y)
        # Floor surface line
        pygame.draw.line(self.screen, self.floor_color, left, right, 3)
        # Filled ground below
        ground_rect = pygame.Rect(
            left[0],
            left[1],
            right[0] - left[0],
            self.screen_h - left[1],
        )
        darker = tuple(max(0, c - 20) for c in self.floor_color)
        pygame.draw.rect(self.screen, darker, ground_rect)

    def _draw_robot(self, robot: RobotBody, tint: tuple[int, ...]) -> None:
        """Draw all segments and joints of a robot."""
        # Draw body segments
        for body in robot.bodies:
            ud = getattr(body, "userData", None) or {}
            part = ud.get("part", "")

            for fixture in body.fixtures:
                shape = fixture.shape

                # Choose color: blend segment base color with team tint
                seg_color = self._get_segment_color(part, tint)

                if hasattr(shape, "radius"):
                    # Circle (head)
                    pos = body.transform * shape.pos
                    center = self.world_to_screen(pos.x, pos.y)
                    radius = self.scale(shape.radius)
                    pygame.draw.circle(self.screen, seg_color, center, radius)
                    pygame.draw.circle(
                        self.screen, (40, 40, 50), center, radius, 2
                    )

                    # Eyes
                    if "head" in part:
                        self._draw_eyes(body, shape, tint)
                else:
                    # Polygon
                    vertices = [
                        (body.transform * v) for v in shape.vertices
                    ]
                    points = [self.world_to_screen(v.x, v.y) for v in vertices]
                    if len(points) >= 3:
                        pygame.draw.polygon(self.screen, seg_color, points)
                        pygame.draw.polygon(
                            self.screen, (40, 40, 50), points, 2
                        )

        # Draw joint connection dots
        for joint in robot.joint_list:
            anchor = joint.anchorA
            pos = self.world_to_screen(anchor.x, anchor.y)
            pygame.draw.circle(self.screen, (100, 100, 110), pos, 4)

        # HP bar above head
        self._draw_hp_bar(robot, tint)

    def _draw_eyes(
        self, head_body, head_shape, tint: tuple[int, ...]
    ) -> None:
        """Draw two small glowing eyes on the head."""
        pos = head_body.transform * head_shape.pos
        angle = head_body.angle
        r = head_shape.radius * 0.4
        for side in [-1, 1]:
            ex = pos.x + r * math.cos(angle) + side * r * 0.5 * math.cos(
                angle + math.pi / 2
            )
            ey = pos.y + r * math.sin(angle) + side * r * 0.5 * math.sin(
                angle + math.pi / 2
            )
            sp = self.world_to_screen(ex, ey)
            # Glow
            glow_color = tuple(min(255, c + 100) for c in tint)
            pygame.draw.circle(self.screen, glow_color, sp, 3)
            pygame.draw.circle(self.screen, (255, 255, 255), sp, 1)

    def _draw_hp_bar(self, robot: RobotBody, tint: tuple[int, ...]) -> None:
        """Draw HP bar above the robot's head."""
        hx, hy = robot.head.position.x, robot.head.position.y
        bar_w = 40
        bar_h = 5
        sx, sy = self.world_to_screen(hx, hy + 0.4)

        bg_rect = pygame.Rect(sx - bar_w // 2, sy - bar_h, bar_w, bar_h)
        pygame.draw.rect(self.screen, (60, 60, 60), bg_rect)

        hp_frac = max(0.0, robot.hp / robot.max_hp)
        hp_rect = pygame.Rect(
            sx - bar_w // 2, sy - bar_h, int(bar_w * hp_frac), bar_h
        )
        hp_color = (
            int(255 * (1 - hp_frac)),
            int(255 * hp_frac),
            0,
        )
        pygame.draw.rect(self.screen, hp_color, hp_rect)
        pygame.draw.rect(self.screen, (200, 200, 200), bg_rect, 1)

    def _draw_hud(self, arena: Arena) -> None:
        """Draw HUD: large HP bars, timer, etc."""
        # Top HP bars
        y_bar = 20
        bar_w = 250
        bar_h = 20

        for i, (robot, tint, align_x) in enumerate(
            [
                (arena.robot1, self.robot1_tint, 30),
                (arena.robot2, self.robot2_tint, self.screen_w - 30 - bar_w),
            ]
        ):
            if robot is None:
                continue

            label = f"Robot {i + 1}"
            txt = self.font.render(label, True, tint)
            self.screen.blit(txt, (align_x, y_bar - 2))

            bar_rect = pygame.Rect(align_x, y_bar + 20, bar_w, bar_h)
            pygame.draw.rect(self.screen, (50, 50, 50), bar_rect)

            hp_frac = max(0.0, robot.hp / robot.max_hp)
            fill_rect = pygame.Rect(
                align_x, y_bar + 20, int(bar_w * hp_frac), bar_h
            )
            hp_col = (
                int(255 * (1 - hp_frac)),
                int(255 * hp_frac),
                0,
            )
            pygame.draw.rect(self.screen, hp_col, fill_rect)
            pygame.draw.rect(self.screen, (180, 180, 180), bar_rect, 1)

            hp_txt = self.font.render(
                f"{robot.hp:.0f}/{robot.max_hp:.0f}", True, (220, 220, 220)
            )
            self.screen.blit(hp_txt, (align_x + 5, y_bar + 21))

        # Title
        title = self.big_font.render("ROBO-SPORT", True, (220, 180, 50))
        title_rect = title.get_rect(center=(self.screen_w // 2, y_bar + 10))
        self.screen.blit(title, title_rect)

    def _get_segment_color(
        self, part: str, tint: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Blend base gray with team tint depending on the body part."""
        if "head" in part:
            base = (200, 200, 220)
        elif "torso" in part:
            base = (160, 160, 180)
        elif "forearm" in part or "fist" in part:
            # Fists are brighter / more tinted
            return tuple(min(255, int(c * 0.9 + t * 0.1)) for c, t in zip((180, 180, 200), tint))
        else:
            base = (140, 140, 160)

        # Blend 70% base + 30% tint
        return tuple(
            min(255, int(b * 0.7 + t * 0.3)) for b, t in zip(base, tint)
        )

    # ── Cleanup ───────────────────────────────────────────────────

    def close(self) -> None:
        if pygame is not None:
            pygame.quit()
