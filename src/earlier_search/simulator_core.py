"""Headless execution of the released Blind-Wayfarer simulator dynamics.

The movement, collision, noise and tree-generation calculations match the
public simulator. Pygame drawing and its clock are omitted because they do not
affect an unrendered run. Exact-colour wall pixels are loaded into an array for
constant-time collision lookup.
"""

from __future__ import annotations

import math
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image


_MAP_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_MAP_CACHE_LIMIT = 4


def load_wall_lookup(path: Path) -> np.ndarray:
    """Return 0=free, 1=black, 2=positive wall, 3=negative wall."""
    key = str(Path(path).resolve())
    cached = _MAP_CACHE.get(key)
    if cached is not None:
        _MAP_CACHE.move_to_end(key)
        return cached
    rgb = np.asarray(Image.open(key).convert("RGB"))
    lookup = np.zeros(rgb.shape[:2], dtype=np.int8)
    lookup[np.all(rgb == (0, 0, 0), axis=2)] = 1
    lookup[np.all(rgb == (0, 0, 1), axis=2)] = 2
    lookup[np.all(rgb == (0, 0, 2), axis=2)] = 3
    lookup.flags.writeable = False
    _MAP_CACHE[key] = lookup
    _MAP_CACHE.move_to_end(key)
    while len(_MAP_CACHE) > _MAP_CACHE_LIMIT:
        _MAP_CACHE.popitem(last=False)
    return lookup


class FastSimulation:
    """Numerically equivalent headless subset of RobotSimulation."""

    def __init__(
        self,
        image_path: Path,
        num_trees: int = 20,
        robot_starting_point=(500, 750),
        width: int = 1000,
        height: int = 1000,
        noise_factor: float = 0.2,
        compass_noise: float = 1.0,
    ):
        self.render = False
        self.manual = False
        self.turning_degree = 30
        self.recovery_angle = 5
        self.robot_starting_point = robot_starting_point
        self.WIDTH, self.HEIGHT = width, height
        self.num_trees = num_trees
        self.noise_factor = noise_factor
        self.compass_noise = compass_noise
        self.robot_width = 8
        self.robot_height = 8
        self.robot_x, self.robot_y = robot_starting_point
        self.robot_angle = 90
        self.robot_speed = 1
        self.trajectory = []
        self.distance_traveled = 0
        self.dist_trigger = self.neg_exp(200)
        self.dist_for_prob = 0
        self.angle_counter = 0
        self.waypoint_flag = True
        self.state = 0
        self.corners = []
        self.loops = 0
        self.wall_lookup = load_wall_lookup(Path(image_path))
        self.random_obstacles = []
        self.prob_stuck = []
        self.path_length = 0
        self.lost_flag = False
        self.stuck_flag = False
        self.start_time = time.time()
        self.starting_point = (self.robot_x, self.robot_y)
        self.desired_orientation = self.robot_angle
        self.generate_standing_trees()
        self.yaw_history = []
        self.yaw_window_size = 1000
        self.coef_auto_corr = 0.0
        self.change_flag = False
        self.turning_direction = 1
        self.collision_vector = "None"
        self.step_length = 0
        self.turn_done = False
        self.move_done = False
        self.desired_angle = 0
        self.step_size = 12

    @staticmethod
    def neg_exp(desired_mean):
        return 10 + random.expovariate(1 / desired_mean)

    def is_obstacle(self, position):
        x, y = int(position[0]), int(position[1])
        if x < 0 or y < 0 or x >= self.WIDTH or y >= self.HEIGHT:
            return [False, 0]
        value = int(self.wall_lookup[y, x])
        if value == 0:
            return [False, 0]
        return [True, {1: 0, 2: 1, 3: -1}[value]]

    def get_compass_angle(self, angle):
        if len(self.yaw_history) > self.yaw_window_size:
            self.yaw_history.pop(0)
        angle_with_noise = np.random.normal(angle, self.compass_noise)
        self.yaw_history.append(angle_with_noise)
        return angle_with_noise

    def get_path_length(self):
        return int(self.path_length)

    def generate_standing_trees(self):
        tree_radius = 5
        for _ in range(self.num_trees):
            while True:
                x = random.randint(tree_radius, self.WIDTH - tree_radius)
                y = random.randint(tree_radius, self.HEIGHT - tree_radius)
                r_x, r_y = self.robot_starting_point
                if r_x - 30 <= x <= r_x + 30 and r_y - 30 <= y <= r_y + 30:
                    continue
                is_valid = True
                for dx in range(-tree_radius, tree_radius + 1):
                    for dy in range(-tree_radius, tree_radius + 1):
                        if math.sqrt(dx**2 + dy**2) <= tree_radius:
                            if self.is_obstacle((x + dx, y + dy))[0]:
                                is_valid = False
                                break
                    if not is_valid:
                        break
                if is_valid:
                    for obs in self.random_obstacles:
                        distance = math.sqrt((obs[0][0] - x) ** 2 + (obs[0][1] - y) ** 2)
                        if distance < obs[1] + tree_radius:
                            is_valid = False
                            break
                if is_valid:
                    self.random_obstacles.append([[x, y], tree_radius, (34, 139, 34)])
                    break

    def detect_collision(self, x, y, angle):
        half_width = self.robot_width / 2
        half_height = self.robot_height / 2
        rad_angle = math.radians(angle)
        cos_a, sin_a = math.cos(rad_angle), math.sin(rad_angle)
        corners = [
            (x + half_width * cos_a - half_height * sin_a, y - half_width * sin_a - half_height * cos_a),
            (x - half_width * cos_a - half_height * sin_a, y + half_width * sin_a - half_height * cos_a),
            (x - half_width * cos_a + half_height * sin_a, y + half_width * sin_a + half_height * cos_a),
            (x + half_width * cos_a + half_height * sin_a, y - half_width * sin_a + half_height * cos_a),
        ]
        left_collision = False
        right_collision = False
        obstacle_ori_sign = 0
        for i, corner in enumerate(corners):
            collision_check = self.is_obstacle(corner)
            obstacle_ori_sign = collision_check[1]
            if collision_check[0]:
                if i == 3:
                    right_collision = True
                elif i == 0:
                    left_collision = True
                break
        if left_collision and right_collision:
            return ["front", obstacle_ori_sign]
        if left_collision:
            return ["left", obstacle_ori_sign]
        if right_collision:
            return ["right", obstacle_ori_sign]
        num_samples = 5
        for i in range(len(corners)):
            start_corner = corners[i]
            end_corner = corners[(i + 1) % len(corners)]
            for j in range(num_samples):
                sample_point = (
                    start_corner[0] + (end_corner[0] - start_corner[0]) * j / num_samples,
                    start_corner[1] + (end_corner[1] - start_corner[1]) * j / num_samples,
                )
                collision_check = self.is_obstacle(sample_point)
                obstacle_ori_sign = collision_check[1]
                if collision_check[0]:
                    if i == 3:
                        right_collision = True
                    elif i == 0:
                        left_collision = True
                    break
        if left_collision and right_collision:
            return ["front", obstacle_ori_sign]
        if left_collision:
            return ["left", obstacle_ori_sign]
        if right_collision:
            return ["right", obstacle_ori_sign]
        for obs in self.random_obstacles:
            if math.sqrt((obs[0][0] - x) ** 2 + (obs[0][1] - y) ** 2) < obs[1] + self.robot_height / 2:
                dist_obs = obs[1] + self.robot_height / 2
                dist_left = math.sqrt((obs[0][0] - corners[0][0]) ** 2 + (obs[0][1] - corners[0][1]) ** 2)
                dist_right = math.sqrt((obs[0][0] - corners[3][0]) ** 2 + (obs[0][1] - corners[3][1]) ** 2)
                if dist_left < dist_obs and dist_right < dist_obs:
                    return ["front", 0]
                if dist_left < dist_obs:
                    return ["left", 0]
                if dist_right < dist_obs:
                    return ["right", 0]
        return ["None", 0]

    def move_forward(self):
        noise = np.random.normal(0, self.noise_factor)
        for step in range(self.robot_speed, 0, -1):
            new_x = self.robot_x + step * math.cos(noise + math.radians(self.robot_angle))
            new_y = self.robot_y - step * math.sin(noise + math.radians(self.robot_angle))
            if self.detect_collision(new_x, new_y, self.robot_angle)[0] == "None":
                self.distance_traveled += step
                self.dist_for_prob += step
                self.path_length += step
                self.robot_x, self.robot_y = new_x, new_y
                break

    def move_backward(self):
        noise = np.random.normal(0, self.noise_factor)
        move_step = 3 * self.robot_speed
        for step in range(move_step, 0, -1):
            new_x = self.robot_x - step * math.cos(noise + math.radians(self.robot_angle))
            new_y = self.robot_y + step * math.sin(noise + math.radians(self.robot_angle))
            if self.detect_collision(new_x, new_y, self.robot_angle)[0] == "None":
                self.robot_x, self.robot_y = new_x, new_y
                self.path_length += step
                break

    def rotate_right(self, wp_flag=False):
        if wp_flag:
            new_angle = (self.robot_angle - 2) % 360
            if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
                self.robot_angle = new_angle
        else:
            new_angle = (self.robot_angle - self.turning_degree) % 360
            if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
                self.angle_counter += self.turning_degree
                self.robot_angle = new_angle

    def rotate_left(self, wp_flag=False):
        if wp_flag:
            new_angle = (self.robot_angle + 2) % 360
            if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
                self.robot_angle = new_angle
        else:
            new_angle = (self.robot_angle + self.turning_degree) % 360
            if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
                self.angle_counter -= self.turning_degree
                self.robot_angle = new_angle

    def recovery_left(self):
        new_angle = (self.robot_angle + self.recovery_angle) % 360
        if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
            self.angle_counter -= self.recovery_angle
            self.robot_angle = new_angle

    def recovery_right(self):
        new_angle = (self.robot_angle - self.recovery_angle) % 360
        if self.detect_collision(self.robot_x, self.robot_y, new_angle)[0] == "None":
            self.angle_counter += self.recovery_angle
            self.robot_angle = new_angle

    def collision_check(self):
        collision_detected = self.detect_collision(
            self.robot_x + self.robot_speed * math.cos(math.radians(self.robot_angle)),
            self.robot_y - self.robot_speed * math.sin(math.radians(self.robot_angle)),
            self.robot_angle,
        )
        self.robot_angle = self.get_compass_angle(self.robot_angle)
        self.trajectory.append((self.robot_x, self.robot_y))
        if self.dist_for_prob >= self.dist_trigger:
            collision_detected[0] = "front"
            self.prob_stuck.append([self.robot_x, self.robot_y, self.robot_angle])
            self.dist_trigger = self.neg_exp(200)
            self.dist_for_prob = 0
        return collision_detected
