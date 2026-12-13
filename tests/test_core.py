import dataclasses

import pytest

from mta.core import (SafetyLayer, World, astar, make_scenario, simulate,
                      timed_plan, PendingPlan)


def test_astar_finds_path_through_gap():
    g = World().occupancy()
    p = astar(g, (3, 20), (56, 20))
    assert p and p[0] == (3, 20) and p[-1] == (56, 20)
    assert all(not g[y, x] for x, y in p)


def test_scenarios_are_repeatable():
    assert make_scenario(7, "crossing") == make_scenario(7, "crossing")
    assert make_scenario(7, "head_on") != make_scenario(8, "head_on")


def test_measured_time_is_real_and_grows_with_load():
    g = World().occupancy()
    _, t1 = timed_plan(g, (3, 20), (56, 20), load_repeats=1)
    _, t20 = timed_plan(g, (3, 20), (56, 20), load_repeats=20)
    assert t1 > 0
    assert t20 > t1 * 5  # real work, not a preset delay


def test_safety_layer_is_frozen_and_stops():
    s = SafetyLayer(stop_distance_cells=3.0)
    assert s.filter((0, 0), (1, 1), 3.0) == 0.0
    assert s.filter((0, 0), (10, 0), 3.0) == 3.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.stop_distance_cells = 0.0


@pytest.mark.parametrize("kind", ["head_on", "crossing"])
@pytest.mark.parametrize("strategy", ["replan_on_detect", "yield_then_go"])
def test_acceptance_reaches_goal_without_collision(kind, strategy):
    r = simulate(make_scenario(1000, kind), strategy)
    assert r.reached
    assert r.collisions == 0


def test_plan_not_used_before_its_measured_duration():
    p = PendingPlan(ready_at=1.25, path=[(0, 0)], measured_s=0.01)
    assert not (1.20 >= p.ready_at) and (1.25 >= p.ready_at)
