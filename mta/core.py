"""Measured-time obstacle avoidance: a minimal, reproducible 2D prototype.

Core idea: every path computation is timed with time.perf_counter_ns(), and
its result only becomes usable in the simulation after that measured
duration has elapsed on the simulation clock. Until then the robot keeps
executing its previous plan. No artificial or random delays are added.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------- world ----

@dataclass(frozen=True)
class World:
    width: int = 60
    height: int = 40
    cell: float = 0.25  # metres per grid cell

    def occupancy(self) -> np.ndarray:
        g = np.zeros((self.height, self.width), dtype=bool)
        g[0, :] = g[-1, :] = True
        g[:, 0] = g[:, -1] = True
        g[8:32, 28:30] = True  # a static wall with gaps top and bottom
        g[18:22, 28:30] = False
        return g


@dataclass(frozen=True)
class Scenario:
    seed: int
    kind: str  # "head_on" | "crossing"
    start: tuple[int, int]
    goal: tuple[int, int]
    obs_start: tuple[float, float]
    obs_vel: tuple[float, float]  # cells per second


def make_scenario(seed: int, kind: str) -> Scenario:
    """Identical, repeatable scenario for a given (seed, kind)."""
    rng = np.random.default_rng(seed)
    y = int(rng.integers(17, 23))
    start, goal = (3, y), (56, y)
    if kind == "head_on":
        obs_start = (50.0, float(y) + rng.uniform(-0.5, 0.5))
        obs_vel = (-float(rng.uniform(2.0, 4.0)), 0.0)
    elif kind == "crossing":
        obs_start = (float(rng.integers(36, 44)), 4.0)
        obs_vel = (0.0, float(rng.uniform(2.0, 4.0)))
    else:
        raise ValueError(kind)
    return Scenario(seed, kind, start, goal, obs_start, obs_vel)

# -------------------------------------------------------------- planner ----

def astar(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    """8-connected A* on a boolean occupancy grid (x, y) -> list of cells."""
    h, w = grid.shape
    sx, sy = start
    gx, gy = goal
    if grid[sy, sx] or grid[gy, gx]:
        return None
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
             (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]
    openq = [(0.0, 0.0, start)]
    came, cost = {start: None}, {start: 0.0}
    while openq:
        _, g, cur = heapq.heappop(openq)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came[cur]
            return path[::-1]
        if g > cost[cur]:
            continue
        x, y = cur
        for dx, dy, c in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < w and 0 <= ny < h) or grid[ny, nx]:
                continue
            if dx and dy and (grid[y, nx] or grid[ny, x]):
                continue  # no corner cutting
            ng = g + c
            if ng < cost.get((nx, ny), math.inf):
                cost[(nx, ny)] = ng
                came[(nx, ny)] = cur
                f = ng + math.hypot(gx - nx, gy - ny)
                heapq.heappush(openq, (f, ng, (nx, ny)))
    return None


def with_obstacle(grid: np.ndarray, centre, radius_cells: float) -> np.ndarray:
    g = grid.copy()
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    g |= (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius_cells ** 2
    return g


def timed_plan(grid, start, goal, load_repeats: int = 1):
    """Run the planner and return (path, measured_seconds).

    load_repeats is the calibrated computational load: the same plan is
    recomputed that many times, so the measured duration grows with real
    work, never with an injected sleep.
    """
    t0 = time.perf_counter_ns()
    path = None
    for _ in range(max(1, load_repeats)):
        path = astar(grid, start, goal)
    return path, (time.perf_counter_ns() - t0) / 1e9

# --------------------------------------------------------------- safety ----

@dataclass(frozen=True)
class SafetyLayer:
    """Independent stop rule. Frozen: strategies cannot change it."""
    stop_distance_cells: float = 3.0

    def filter(self, robot_xy, obstacle_xy, commanded_speed: float) -> float:
        d = math.dist(robot_xy, obstacle_xy)
        return 0.0 if d < self.stop_distance_cells else commanded_speed

# ------------------------------------------------------------ simulation ---

@dataclass
class PendingPlan:
    ready_at: float
    path: list | None
    measured_s: float


@dataclass
class Result:
    scenario: Scenario
    strategy: str
    reached: bool
    sim_time_s: float
    min_clearance_cells: float
    collisions: int  # robot moving while in contact (robot at fault)
    safety_stops: int
    plans: int
    mean_plan_ms: float
    max_plan_ms: float
    contacts: int = 0  # any contact, incl. obstacle driving into a stopped robot
    frames: list = field(default_factory=list, repr=False)


STRATEGIES = ("replan_on_detect", "yield_then_go")


def simulate(sc: Scenario, strategy: str, *, dt: float = 0.05, speed: float = 3.0,
             sense_cells: float = 12.0, obs_radius: float = 2.5, load_repeats: int = 1,
             time_limit: float = 60.0, safety: SafetyLayer = SafetyLayer(),
             record: bool = False) -> Result:
    """One encounter. Public demo strategies only; the real ones plug in here."""
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    world = World()
    base = world.occupancy()
    path, ms = timed_plan(base, sc.start, sc.goal, load_repeats)
    plan_times = [ms]
    pending: PendingPlan | None = None
    robot = np.array(sc.start, dtype=float)
    obs = np.array(sc.obs_start, dtype=float)
    vel = np.array(sc.obs_vel, dtype=float)
    idx, t = 0, 0.0
    min_clear, collisions, stops, contacts = math.inf, 0, 0, 0
    frames = []
    while t < time_limit:
        # 1) obstacle moves
        obs = obs + vel * dt
        d = float(np.linalg.norm(robot - obs))
        min_clear = min(min_clear, d)
        # 2) a pending plan becomes usable only after its measured duration
        if pending and t >= pending.ready_at:
            if pending.path:
                path, idx = pending.path, 0
            pending = None
        # 3) strategy decides
        cmd = speed
        if d < sense_cells and pending is None:
            if strategy == "replan_on_detect":
                here = (int(round(robot[0])), int(round(robot[1])))
                g = with_obstacle(base, obs, obs_radius)
                g[here[1], here[0]] = False
                new, secs = timed_plan(g, here, sc.goal, load_repeats)
                plan_times.append(secs)
                pending = PendingPlan(t + secs, new, secs)
            elif strategy == "yield_then_go":
                cmd = 0.0 if d < sense_cells * 0.6 else speed * 0.5
        # 4) independent safety layer has the last word
        v = safety.filter(robot, obs, cmd)
        if v == 0.0 and cmd > 0.0:
            stops += 1
        if d < 1.0:
            contacts += 1
            if v > 0.0:
                collisions += 1  # robot-at-fault: it was still moving
        # 5) follow current path
        step = v * dt
        while step > 0 and path and idx < len(path) - 1:
            target = np.array(path[idx + 1], dtype=float)
            seg = target - robot
            n = float(np.linalg.norm(seg))
            if n <= step:
                robot, step, idx = target, step - n, idx + 1
            else:
                robot, step = robot + seg / n * step, 0.0
        if record:
            frames.append((t, robot.copy(), obs.copy(), list(path or [])))
        t += dt
        if path and idx >= len(path) - 1:
            return Result(sc, strategy, True, t, min_clear, collisions, stops,
                          len(plan_times), 1e3 * float(np.mean(plan_times)),
                          1e3 * float(np.max(plan_times)), contacts, frames)
    return Result(sc, strategy, False, t, min_clear, collisions, stops, len(plan_times),
                  1e3 * float(np.mean(plan_times)), 1e3 * float(np.max(plan_times)), contacts, frames)
