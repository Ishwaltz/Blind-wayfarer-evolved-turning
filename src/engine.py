"""Audited sensing interface and paired simulator for the rule-discovery pilot.

Only movement/compass random-number plumbing and environment freezing differ
from the copied core. Forest-Pledge control logic is preserved. All learned
inputs are explicit records; geometry and outcome labels are separate.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from functools import lru_cache
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parents[1] / "results/cache/matplotlib")

import numpy as np
from PIL import Image, ImageDraw
from vendor.simulator_core import FastSimulation
from vendor.controllers import ForestPledgeAgent
from vendor import simulator_core as _core
_core._MAP_CACHE_LIMIT = 64

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text())
RESULTS = ROOT / "results"
ACTIONS = np.asarray(CONFIG["actions"], dtype=int)
HORIZON = CONFIG["horizon"]
FEATURES = ["heading_error_deg", "heading_change_deg", "forward_command_cycles",
            "cycles_since_pivot", "blocked", "previous_angle_deg", "turn_counter_deg",
            "first_recovery_turn"]
GROUPS = {"heading": [0, 1], "progress": [2, 3], "contact_stage": [4, 7],
          "previous_action": [5], "turn_counter": [6]}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    def numeric(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError("Unsupported JSON value: %r" % type(value))
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=numeric) + "\n")
    tmp.replace(path)


def seed_for(*parts):
    value = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")


def layouts(split):
    spec = CONFIG["splits"][split]
    if split == "legacy":
        return [dict(split=split, family="legacy_public", index=i,
                     layout_id="legacy_saved_%04d" % i, geometry_seed=i)
                for i in range(spec["counts"][0])]
    return [dict(split=split, family=family, index=i,
                 layout_id="%s_%s_%04d_g%d" % (split, family, i, spec["seed_offset"] + f*10000+i),
                 geometry_seed=spec["seed_offset"] + f * 10000 + i)
            for f, (family, count) in enumerate(zip(CONFIG["families"], spec["counts"]))
            for i in range(count)]


def environment_directory(spec):
    return RESULTS / "environments" / spec["layout_id"]


def prepare_environment(spec):
    directory = environment_directory(spec)
    metadata_path = directory / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["geometry_seed"] != spec["geometry_seed"]:
            raise RuntimeError("Cached environment seed mismatch")
        return metadata
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / "map.png"
    if spec["family"] == "legacy_public":
        source = ROOT / "data/saved_local" / ("seed_%d" % spec["index"])
        geometry = json.loads((source / "geometry.json").read_text())
        image_path.write_bytes((source / "map.png").read_bytes())
        pixel_hash = hashlib.sha256(np.asarray(Image.open(image_path).convert("RGB")).tobytes()).hexdigest()
        metadata = dict(spec, trees=geometry["trees"], parameters={}, wall_sha256=pixel_hash,
                        geometry_sha256=hashlib.sha256((pixel_hash+json.dumps(geometry["trees"])).encode()).hexdigest(),
                        source_geometry_id=geometry.get("geometry_id"), geometry_descriptors={},
                        provenance="Saved local trial-0 geometry, not verified authors' published seeds; new paired noise.")
        atomic_json(metadata_path, metadata)
        return metadata
    rng = np.random.RandomState(spec["geometry_seed"])
    params = {}
    if spec["family"] == "public_generator":
        import matplotlib.pyplot as plt
        from vendor import maze_generator
        random.seed(spec["geometry_seed"])
        np.random.seed(spec["geometry_seed"])
        maze_generator.plot_recursive_lines(size=25)
        plt.gcf().savefig(image_path)
        plt.close("all")
        params["public_generator_min_size"] = 25
    else:
        canvas = Image.new("RGB", (1000, 1000), "white")
        draw = ImageDraw.Draw(canvas)
        if spec["family"] == "narrow_passages":
            gap = [12, 20, 36, 64][spec["index"] % 4]
            stagger = [0, 40, 100][(spec["index"] // 4) % 3]
            centre = int(rng.randint(450, 551))
            for j, y in enumerate((620, 450, 280)):
                x = centre + (stagger if j % 2 else -stagger)
                draw.line((220, y, x - gap // 2, y), fill=(0, 0, 0), width=7)
                draw.line((x + gap // 2, y, 780, y), fill=(0, 0, 0), width=7)
            params.update(gap_px=gap, gap_rover_widths=gap / 8.0, stagger_px=stagger)
        elif spec["family"] == "concave_pockets":
            mouth = [32, 64, 128][spec["index"] % 3]
            depth = [40, 80, 140][(spec["index"] // 3) % 3]
            centre = int(rng.randint(475, 526))
            top = int(rng.randint(440, 521))
            draw.line([(centre-mouth//2, top+depth), (centre-mouth//2, top),
                       (centre+mouth//2, top), (centre+mouth//2, top+depth)],
                      fill=(0, 0, 0), width=7)
            params.update(mouth_px=mouth, depth_px=depth, depth_to_mouth=depth / mouth)
        canvas.save(image_path)
    # Trees belong to geometry, never to a sensor-noise seed.
    random.seed(seed_for("trees", spec["geometry_seed"]))
    np.random.seed(seed_for("unused-constructor-noise", spec["geometry_seed"]))
    sim = FastSimulation(image_path, num_trees=0)
    count = 20
    trees = []
    clusters = [(400, 540), (560, 360), (600, 610), (350, 250)]
    attempts = 0
    while len(trees) < count:
        attempts += 1
        if attempts > 200000:
            raise RuntimeError("tree placement failed: " + spec["layout_id"])
        if spec["family"] == "clustered_trunks":
            cx, cy = clusters[len(trees) // 5]
            x, y = int(rng.normal(cx, 25)), int(rng.normal(cy, 25))
        else:
            x, y = int(rng.randint(100, 901)), int(rng.randint(80, 701))
        if not (6 < x < 994 and 6 < y < 994) or abs(x-500) < 30 and abs(y-750) < 30:
            continue
        separation = 45 if spec["family"] == "isolated_trunks" else 11
        if any(math.hypot(x-t[0][0], y-t[0][1]) < separation for t in trees):
            continue
        if any(sim.is_obstacle((x+dx, y+dy))[0]
               for dx in range(-5, 6) for dy in range(-5, 6) if dx*dx+dy*dy <= 25):
            continue
        trees.append([[x, y], 5, [34, 139, 34]])
    if spec["family"] == "public_generator":
        # Use the released placement algorithm for the public-generator family.
        random.seed(seed_for("trees", spec["geometry_seed"]))
        sim.num_trees = count
        sim.random_obstacles = []
        sim.generate_standing_trees()
        trees = sim.random_obstacles
    wall_fraction = float(np.mean(sim.wall_lookup > 0))
    points = np.asarray([t[0] for t in trees], float)
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    pixel_hash = hashlib.sha256(np.asarray(Image.open(image_path).convert("RGB")).tobytes()).hexdigest()
    metadata = dict(spec, trees=trees, parameters=params, wall_sha256=pixel_hash,
                    geometry_sha256=hashlib.sha256((pixel_hash+json.dumps(trees)).encode()).hexdigest(),
                    geometry_descriptors=dict(wall_pixel_fraction=wall_fraction,
                        tree_nearest_mean_px=float(nearest.mean()),
                        tree_nearest_cv=float(nearest.std()/nearest.mean())))
    atomic_json(metadata_path, metadata)
    return metadata


@lru_cache(maxsize=64)
def motion_draws(noise_seed):
    draws = np.random.RandomState(seed_for("motion", noise_seed)).normal(size=(HORIZON+2, 4))
    draws.flags.writeable = False
    return draws


class FrozenSimulation(FastSimulation):
    """Fixed geometry and separate noise streams indexed by cycle/command slot."""
    def __init__(self, spec, noise_seed):
        self.metadata = prepare_environment(spec)
        self._fixed_trees = self.metadata["trees"]
        self.noise_seed = int(noise_seed)
        self._stuck_rng = random.Random(seed_for("stuck", noise_seed))
        self._draws = motion_draws(noise_seed)
        self._cycle = 0
        self._forward_slot = 0
        super().__init__(environment_directory(spec) / "map.png", num_trees=20)
        self.forward_commands_this_cycle = 0

    def generate_standing_trees(self):
        self.random_obstacles = copy.deepcopy(self._fixed_trees)

    def neg_exp(self, desired_mean):
        return 10 + self._stuck_rng.expovariate(1 / desired_mean)

    def begin_cycle(self, cycle):
        self._cycle = int(cycle)
        self._forward_slot = 0
        self.forward_commands_this_cycle = 0

    def get_compass_angle(self, angle):
        return angle + self.compass_noise * self._draws[self._cycle, 0]

    def move_forward(self):
        slot = 1 + min(self._forward_slot, 1)
        self._forward_slot += 1
        self.forward_commands_this_cycle += 1
        noise = self.noise_factor * self._draws[self._cycle, slot]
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
        noise = self.noise_factor * self._draws[self._cycle, 3]
        for step in range(3*self.robot_speed, 0, -1):
            new_x = self.robot_x - step * math.cos(noise + math.radians(self.robot_angle))
            new_y = self.robot_y + step * math.sin(noise + math.radians(self.robot_angle))
            if self.detect_collision(new_x, new_y, self.robot_angle)[0] == "None":
                self.robot_x, self.robot_y = new_x, new_y
                self.path_length += step
                break

    def resample_future(self, future_seed):
        self._draws = np.random.RandomState(seed_for("future-motion", future_seed)).normal(size=(HORIZON+2, 4))
        self._stuck_rng = random.Random(seed_for("future-stuck", future_seed))
        # Conditional residual of the original 10 + exponential renewal distance.
        self.dist_trigger = max(10.0, self.dist_for_prob) + self._stuck_rng.expovariate(1/200)


class Constant:
    def __init__(self, angle=30):
        self.angle = int(angle)

    def choose(self, history):
        return self.angle


def wrap(degrees):
    return (degrees + 180) % 360 - 180


class SensorAgent(ForestPledgeAgent):
    """Original control with an explicit input boundary at recovery pivots."""
    def __init__(self, sim, selector, capture=None):
        super().__init__(sim)
        self.selector = selector
        self.capture = capture
        self.history = []
        self.forward_cycles = 0
        self.last_pivot_cycle = -1
        self.previous_heading = 90.0
        self.previous_angle = 30
        self.first_pivot = False
        self.pivot_count = 0
        self.angle_counts = {str(int(a)): 0 for a in ACTIONS}

    def record(self, collision):
        return [float(wrap(self.sim.robot_angle-90)), float(wrap(self.sim.robot_angle-self.previous_heading)),
                self.forward_cycles, self.sim._cycle-self.last_pivot_cycle,
                int(collision[0] != "None"), self.previous_angle,
                float(self.sim.angle_counter), int(self.first_pivot)]

    def recover(self, collision, angle):
        if angle not in ACTIONS:
            raise ValueError("invalid angle")
        self.sim.move_backward()
        old = self.sim.turning_degree
        self.sim.turning_degree = int(angle)
        try:
            self.sim.rotate_right()
        finally:
            self.sim.turning_degree = old
        self.previous_heading = self.sim.robot_angle
        self.previous_angle = int(angle)
        self.last_pivot_cycle = self.sim._cycle
        self.forward_cycles = 0
        self.first_pivot = False
        self.pivot_count += 1
        self.angle_counts[str(int(angle))] += 1
        if collision[0] == "None":
            self.state = 0

    def step(self):
        sim = self.sim
        collision = sim.collision_check()
        if 90-self.tolerance <= sim.robot_angle <= 90+self.tolerance:
            sim.angle_counter = 0
        if self.state == 0:
            if not sim.waypoint_flag:
                sim.move_forward()
                if sim.distance_traveled >= self.step_size:
                    if sim.angle_counter < self.tolerance:
                        sim.waypoint_flag = True
                    else:
                        sim.recovery_left()
                        sim.move_forward()
            else:
                if 90+self.tolerance < sim.robot_angle < 270:
                    sim.rotate_right(wp_flag=True)
                elif sim.robot_angle < 90-self.tolerance or sim.robot_angle >= 270:
                    sim.rotate_left(wp_flag=True)
                else:
                    sim.move_forward()
            if sim.forward_commands_this_cycle:
                self.forward_cycles += 1
            if collision[0] != "None":
                self.state = 1
                self.first_pivot = True
                sim.waypoint_flag = False
                sim.distance_traveled = 0
        else:
            self.history.append(self.record(collision))
            self.history = self.history[-8:]
            if self.capture is not None:
                self.capture(self, collision)
            self.recover(collision, self.selector.choose(self.history))


def termination(sim):
    if sim.robot_y < 0:
        return "destination_line"
    if sim.robot_x < 0 or sim.robot_x > sim.WIDTH or sim.robot_y > sim.HEIGHT:
        return "boundary_exit"
    if sim.get_path_length() > 20000:
        return "path_cap"
    return None


def outcome(agent, cycles, ending):
    sim = agent.sim
    success = ending in ("destination_line", "boundary_exit")
    return dict(success=success, destination_success=ending == "destination_line",
                termination=ending, control_cycles=int(cycles),
                budgeted_cycles=int(cycles if success else HORIZON),
                raw_path_px=float(sim.path_length), final_x=sim.robot_x, final_y=sim.robot_y,
                final_angle=sim.robot_angle, turn_counter=sim.angle_counter,
                recovery_pivots=getattr(agent, "pivot_count", None),
                non30_pivots=sum(v for a,v in getattr(agent,"angle_counts",{}).items() if a != "30"),
                angle_counts=getattr(agent, "angle_counts", {}))


def run_episode(spec, trial, selector=None, capture=None, original=False):
    sim = FrozenSimulation(spec, seed_for("episode-noise", spec["layout_id"], trial))
    agent = ForestPledgeAgent(sim) if original else SensorAgent(sim, selector or Constant(), capture)
    ending = None
    for cycle in range(HORIZON):
        sim.begin_cycle(cycle)
        agent.step()
        ending = termination(sim)
        if ending:
            break
    return dict(layout_id=spec["layout_id"], family=spec["family"], trial=int(trial),
                **outcome(agent, cycle+1, ending or "iteration_limit"))


def snapshot(agent, collision):
    excluded = {"wall_lookup", "_draws", "_stuck_rng", "trajectory", "yaw_history", "metadata"}
    sim = {k: copy.deepcopy(v) for k, v in agent.sim.__dict__.items() if k not in excluded}
    state = {k: copy.deepcopy(v) for k, v in agent.__dict__.items() if k not in {"sim", "selector", "capture"}}
    return dict(sim=sim, agent=state, collision=copy.deepcopy(collision),
                history=copy.deepcopy(agent.history))


def continue_snapshot(spec, saved, angle, future_seed, continuation=None):
    sim = FrozenSimulation(spec, future_seed)
    sim.__dict__.update(copy.deepcopy(saved["sim"]))
    sim.trajectory = []
    sim.yaw_history = []
    sim.resample_future(future_seed)
    agent = SensorAgent(sim, continuation or Constant())
    # Constructor resets baseline bookkeeping, so restore simulation afterwards.
    sim.__dict__.update(copy.deepcopy(saved["sim"]))
    sim.resample_future(future_seed)
    agent.__dict__.update(copy.deepcopy(saved["agent"]))
    agent.recover(saved["collision"], int(angle))
    ending = termination(sim)
    cycles = sim._cycle + 1
    if ending:
        return outcome(agent, cycles, ending)
    for cycle in range(sim._cycle+1, HORIZON):
        sim.begin_cycle(cycle)
        agent.step()
        cycles = cycle+1
        ending = termination(sim)
        if ending:
            break
    return outcome(agent, cycles, ending or "iteration_limit")


def encode_history(history, length, groups):
    indices = sorted(i for group in groups for i in GROUPS[group])
    values = []
    for lag in range(length):
        if lag < len(history):
            record = history[-1-lag]
            values.extend(record[i] for i in indices)
            values.append(1.0)
        else:
            values.extend([0.0]*(len(indices)+1))
    return np.asarray(values, dtype=np.float32)


def feature_names(length, groups):
    indices = sorted(i for group in groups for i in GROUPS[group])
    return ["lag%d_%s" % (lag, name) for lag in range(length)
            for name in [FEATURES[i] for i in indices]+["record_present"]]
