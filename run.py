"""Run the batch experiment, write CSV + summary, render a GIF.

    python run.py --encounters 20
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from mta.core import STRATEGIES, World, make_scenario, simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encounters", type=int, default=20)
    ap.add_argument("--load", type=int, default=1, help="calibrated load (planner repeats)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for i in range(a.encounters):
        kind = "head_on" if i % 2 == 0 else "crossing"
        sc = make_scenario(1000 + i, kind)
        for s in STRATEGIES:
            r = simulate(sc, s, load_repeats=a.load)
            rows.append(dict(encounter=i, seed=sc.seed, kind=kind, strategy=s,
                             reached=r.reached, time_s=round(r.sim_time_s, 2),
                             min_clearance_cells=round(r.min_clearance_cells, 2),
                             collisions=r.collisions, contacts=r.contacts, safety_stops=r.safety_stops,
                             plans=r.plans, mean_plan_ms=round(r.mean_plan_ms, 3),
                             max_plan_ms=round(r.max_plan_ms, 3)))
    with open(os.path.join(a.out, "encounters.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'strategy':18} reached  at-fault  contacts  mean_plan_ms  max_plan_ms  min_clear")
    for s in STRATEGIES:
        rs = [r for r in rows if r["strategy"] == s]
        print(f"{s:18} {sum(r['reached'] for r in rs):3}/{len(rs):<3} "
              f"{sum(r['collisions'] for r in rs):8} {sum(r['contacts'] for r in rs):9} "
              f"{sum(r['mean_plan_ms'] for r in rs)/len(rs):13.3f} "
              f"{max(r['max_plan_ms'] for r in rs):12.3f} "
              f"{min(r['min_clearance_cells'] for r in rs):10.2f}")
    render_gif(os.path.join(a.out, "encounter.gif"))


def render_gif(path):
    sc = make_scenario(1000, "head_on")
    r = simulate(sc, "replan_on_detect", record=True)
    grid = World().occupancy()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.imshow(grid, cmap="Greys", origin="lower")
    (pl,) = ax.plot([], [], "b-", lw=1, alpha=0.6, label="current plan")
    (rb,) = ax.plot([], [], "go", ms=8, label="robot")
    (ob,) = ax.plot([], [], "ro", ms=10, label="moving obstacle")
    ax.plot(*sc.goal, "g*", ms=12)
    title = ax.set_title("")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    frames = r.frames[::2]

    def upd(k):
        t, robot, obs, plan = frames[k]
        if plan:
            xs, ys = zip(*plan)
            pl.set_data(xs, ys)
        rb.set_data([robot[0]], [robot[1]])
        ob.set_data([obs[0]], [obs[1]])
        title.set_text(f"t={t:5.2f}s  replan_on_detect  (plans use measured compute time)")
        return pl, rb, ob, title

    animation.FuncAnimation(fig, upd, frames=len(frames), blit=False).save(
        path, writer=animation.PillowWriter(fps=20))
    plt.close(fig)
    print("GIF:", path)


if __name__ == "__main__":
    main()
