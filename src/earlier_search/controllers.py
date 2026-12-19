"""Unchanged Forest-Pledge and angle-selecting recovery controller."""

from __future__ import annotations

import math
import numpy as np


def signed_angle(value):
    return (value + 180.0) % 360.0 - 180.0


class ForestPledgeAgent:
    """Released Forest-Pledge control logic, without rendering code."""

    def __init__(self, sim):
        self.sim = sim
        self.state = 0
        self.tolerance = 5
        self.step_size = 12
        self.sim.waypoint_flag = True
        self.sim.distance_traveled = 0
        self.sim.angle_counter = 0

    def step(self):
        collision_detected = self.sim.collision_check()
        if 90 - self.tolerance <= self.sim.robot_angle <= 90 + self.tolerance:
            self.sim.angle_counter = 0
        if self.state == 0:
            if not self.sim.waypoint_flag:
                self.sim.move_forward()
                if self.sim.distance_traveled >= self.step_size:
                    if self.sim.angle_counter < self.tolerance:
                        self.sim.waypoint_flag = True
                    else:
                        self.sim.recovery_left()
                        self.sim.move_forward()
            else:
                if 90 + self.tolerance < self.sim.robot_angle < 270:
                    self.sim.rotate_right(wp_flag=True)
                elif self.sim.robot_angle < 90 - self.tolerance or self.sim.robot_angle >= 270:
                    self.sim.rotate_left(wp_flag=True)
                else:
                    self.sim.move_forward()
            if collision_detected[0] != "None":
                self.state = 1
                self.sim.waypoint_flag = False
                self.sim.distance_traveled = 0
        elif self.state == 1:
            self.sim.move_backward()
            self.sim.rotate_right()
            if collision_detected[0] == "None":
                self.state = 0


class AdaptiveForestPledgeAgent(ForestPledgeAgent):
    """Forest-Pledge with policy control over recovery-turn magnitude only."""

    def __init__(self, sim, selector, record_decisions=False):
        super().__init__(sim)
        self.selector = selector
        self.record_decisions = record_decisions
        self.decisions = []
        self.forward_cycles_since_pivot = 0
        self.previous_pivot_heading = 90.0
        self.previous_angle = 30
        self.last_blocked_side = "None"
        self.first_pivot_in_recovery = False
        self.pivot_count = 0

    def _observation(self):
        heading_error = signed_angle(self.sim.robot_angle - 90.0)
        heading_change = signed_angle(self.sim.robot_angle - self.previous_pivot_heading)
        side = self.last_blocked_side
        side_one_hot = [float(side == "left"), float(side == "right"), float(side == "front")]
        log_cycles = math.log1p(min(self.forward_cycles_since_pivot, 100)) / math.log(101)
        progress = min(self.forward_cycles_since_pivot / 12.0, 1.0)
        counter = math.radians(signed_angle(self.sim.angle_counter))
        return np.asarray(
            [
                math.sin(math.radians(heading_error)),
                math.cos(math.radians(heading_error)),
                math.sin(math.radians(heading_change)),
                math.cos(math.radians(heading_change)),
                log_cycles,
                *side_one_hot,
                (self.previous_angle - 30.0) / 20.0,
                progress,
                math.sin(counter),
                math.cos(counter),
                float(self.first_pivot_in_recovery),
            ],
            dtype=np.float32,
        )

    def step(self):
        collision_detected = self.sim.collision_check()
        if collision_detected[0] != "None":
            self.last_blocked_side = collision_detected[0]
        if 90 - self.tolerance <= self.sim.robot_angle <= 90 + self.tolerance:
            self.sim.angle_counter = 0
        if self.state == 0:
            moved_forward = False
            before = self.sim.path_length
            if not self.sim.waypoint_flag:
                self.sim.move_forward()
                moved_forward = self.sim.path_length > before
                if self.sim.distance_traveled >= self.step_size:
                    if self.sim.angle_counter < self.tolerance:
                        self.sim.waypoint_flag = True
                    else:
                        self.sim.recovery_left()
                        before_second = self.sim.path_length
                        self.sim.move_forward()
                        moved_forward = moved_forward or self.sim.path_length > before_second
            else:
                if 90 + self.tolerance < self.sim.robot_angle < 270:
                    self.sim.rotate_right(wp_flag=True)
                elif self.sim.robot_angle < 90 - self.tolerance or self.sim.robot_angle >= 270:
                    self.sim.rotate_left(wp_flag=True)
                else:
                    self.sim.move_forward()
                    moved_forward = self.sim.path_length > before
            if moved_forward:
                self.forward_cycles_since_pivot += 1
            if collision_detected[0] != "None":
                self.state = 1
                self.first_pivot_in_recovery = True
                self.sim.waypoint_flag = False
                self.sim.distance_traveled = 0
        elif self.state == 1:
            observation = self._observation()
            selected_angle = int(self.selector.choose(observation))
            if selected_angle < 10 or selected_angle > 50 or selected_angle % 5:
                raise ValueError(f"invalid recovery angle {selected_angle}")
            self.sim.move_backward()
            fixed_angle = self.sim.turning_degree
            self.sim.turning_degree = selected_angle
            try:
                self.sim.rotate_right()
            finally:
                self.sim.turning_degree = fixed_angle
            if self.record_decisions:
                self.decisions.append(
                    {
                        "pivot_index": self.pivot_count,
                        "observation": observation.tolist(),
                        "selected_angle": selected_angle,
                        "x": self.sim.robot_x,
                        "y": self.sim.robot_y,
                    }
                )
            self.pivot_count += 1
            self.previous_pivot_heading = self.sim.robot_angle
            self.previous_angle = selected_angle
            self.forward_cycles_since_pivot = 0
            self.first_pivot_in_recovery = False
            if collision_detected[0] == "None":
                self.state = 0
