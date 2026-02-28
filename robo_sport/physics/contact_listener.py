"""Contact listener for tracking ground contacts and punch hits."""

from __future__ import annotations

from Box2D import b2ContactListener


class FightContactListener(b2ContactListener):
    """Tracks ground contacts for each robot and detects punch hits."""

    def __init__(self) -> None:
        super().__init__()
        # robot_id -> RobotBody  (set by Arena)
        self.robots: dict[int, object] = {}

    def _get_user_data(self, fixture):
        body = fixture.body
        return getattr(body, "userData", None)

    def BeginContact(self, contact):
        udA = self._get_user_data(contact.fixtureA)
        udB = self._get_user_data(contact.fixtureB)

        if udA is None or udB is None:
            # One of the fixtures is the ground / wall
            ground_ud = udA if udB is None else udB
            if ground_ud and isinstance(ground_ud, dict):
                rid = ground_ud.get("robot_id")
                part = ground_ud.get("part", "")
                robot = self.robots.get(rid)
                if robot is not None and part in robot.ground_contacts:
                    robot.ground_contacts[part] = True
            return

        # Both fixtures belong to robots
        if not isinstance(udA, dict) or not isinstance(udB, dict):
            return

        ridA = udA.get("robot_id")
        ridB = udB.get("robot_id")

        if ridA == ridB:
            return  # self-collision: ignore

        # Check for punch: forearm of one robot hitting body of other
        self._check_punch(udA, udB, contact)
        self._check_punch(udB, udA, contact)

    def EndContact(self, contact):
        udA = self._get_user_data(contact.fixtureA)
        udB = self._get_user_data(contact.fixtureB)

        if udA is None or udB is None:
            ground_ud = udA if udB is None else udB
            if ground_ud and isinstance(ground_ud, dict):
                rid = ground_ud.get("robot_id")
                part = ground_ud.get("part", "")
                robot = self.robots.get(rid)
                if robot is not None and part in robot.ground_contacts:
                    robot.ground_contacts[part] = False

    def _check_punch(self, attacker_ud: dict, victim_ud: dict, contact) -> None:
        """If attacker's forearm hits victim's body part, register a hit."""
        if not attacker_ud.get("is_fist", False):
            return

        attacker_id = attacker_ud["robot_id"]
        victim_id = victim_ud["robot_id"]

        attacker = self.robots.get(attacker_id)
        victim = self.robots.get(victim_id)
        if attacker is None or victim is None:
            return

        # Calculate hit velocity (use world manifold normal impulse approximation)
        fist_body = contact.fixtureA.body
        if self._get_user_data(contact.fixtureA) is not attacker_ud:
            fist_body = contact.fixtureB.body

        vel = fist_body.linearVelocity
        speed = (vel.x ** 2 + vel.y ** 2) ** 0.5

        damage = attacker.punch_base_damage + speed * attacker.punch_velocity_scale
        victim.apply_damage(damage)
        victim.hits_received.append(damage)
        attacker.hits_landed.append(damage)

    def PreSolve(self, contact, old_manifold):
        pass

    def PostSolve(self, contact, impulse):
        pass
