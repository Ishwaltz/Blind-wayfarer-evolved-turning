"""Unchanged Forest-Pledge and angle-selecting recovery controller."""

from __future__ import annotations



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
