# Measured-time obstacle avoidance (2D prototype)

A small, reproducible Python prototype of one idea: **a path plan becomes usable only after the real time it took to compute.**

Each A* call is timed with `time.perf_counter_ns()`. Its result goes into a pending slot with `ready_at = now + measured_duration` on the simulation clock. Until then the robot keeps following its previous plan. No `sleep()`, random delay or preset latency is used anywhere. Raising the "load" makes the planner do more real work, and the measured times grow with it.

![encounter](results/encounter.gif)

## What is inside

- `mta/core.py`
  - top-down grid world and two encounter types (`head_on`, `crossing`), each repeatable from a seed;
  - 8-connected A* planner with no corner cutting;
  - timed planning (`timed_plan`) and the pending-plan mechanism;
  - **independent safety layer** (`SafetyLayer`, a frozen dataclass): it gets the last word on speed, and no strategy can change or skip it;
  - two *public demo* strategies: `replan_on_detect` and `yield_then_go`. Real strategies plug into the same slot.
- `run.py`: the batch experiment. It writes `results/encounters.csv`, prints a summary table and renders `results/encounter.gif`.
- `tests/`: pytest checks:
  - A* correctness;
  - scenarios repeat exactly for the same seed;
  - measured time is real and grows with load;
  - the safety layer is frozen and stops the robot;
  - acceptance: every strategy reaches the goal with zero robot-at-fault collisions in both encounter types.

## Run it (no programming needed)

```bash
pip install numpy matplotlib pytest
python -m pytest -q            # 9 checks, all should pass
python run.py --encounters 20  # writes results/ and prints the table
```

Sample output (20 encounters, ordinary laptop):

```
strategy           reached  at-fault  contacts  mean_plan_ms  max_plan_ms  min_clear
replan_on_detect    20/20         0        19         0.659        7.892       0.52
yield_then_go       20/20         0       135         0.516        0.883       0.06
```

- `at-fault` counts contacts while the robot was still moving.
- `contacts` also counts the non-reactive obstacle driving into a robot that had already stopped.

Keeping the two apart matters when you compare strategies honestly.

Plain Python only: NumPy, Matplotlib and pytest. No ROS, no physics engine, no cloud services.
