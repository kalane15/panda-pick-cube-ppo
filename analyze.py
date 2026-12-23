"""Rebuild the tables and charts from saved TensorBoard logs and trajectories."""
import argparse
import csv
import json
import hashlib
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from run_all import RUNS

SOURCE = Path("evidence")
OUT = Path("results")
COLORS = ["#214e89", "#3676c8", "#0c8877", "#b65b24", "#8045a1"]
CHANGES = {
    "baseline": None,
    "max_iters_500": None,
    "box_target_strong": ("box_target", 40.0),
    "qpos_strong": ("robot_target_qpos", 30.0),
    "no_gripper_box": ("gripper_box", 0.0),
}
OBSERVATIONS = {
    "baseline": "displacement_m",
    "max_iters_500": "displacement_m",
    "box_target_strong": "max_z_m",
    "qpos_strong": "closest_m",
    "no_gripper_box": "closest_m",
}


def save_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_config(name):
    folder = SOURCE / name
    run = read_json(folder / "run.json")
    config = read_json(folder / "config.json")
    expected = read_json(SOURCE / "baseline/run.json")
    expected_cfg = read_json(SOURCE / "baseline/config.json")
    expected["name"] = name
    expected["iterations"] = expected_cfg["max_iterations"] = RUNS[name]
    if CHANGES[name]:
        key, value = CHANGES[name]
        expected["env"]["reward_config"]["scales"][key] = value
    assert run["num_envs"] == 4096 and run["seed"] == 1 and run["device"] == "cuda:0"
    assert run["seconds"] > 0
    expected["seconds"] = run["seconds"]
    assert run == expected, name
    assert config == expected_cfg, name
    return run


def training_curve(folder, iterations):
    tb = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    events = tb.Scalars("Training/mean_reward")
    assert events[-1].step == iterations - 1
    assert [e.step for e in events] == list(range(events[0].step, iterations))
    data = {tag: {e.step: e.value for e in tb.Scalars("Episode/" + tag)}
            for tag in ("box_target", "gripper_box", "no_floor_collision", "robot_target_qpos")}
    curve = [dict(iteration=e.step, mean_reward=e.value,
                  **{k: series[e.step] for k, series in data.items()}) for e in events]
    assert all(math.isfinite(x) for row in curve for x in row.values())
    if (folder / "train.log").is_file():
        text = (folder / "train.log").read_text(encoding="utf-8")
        logged = float(re.findall(r"Mean reward:\s*([-0-9.]+)", text)[-1])
        log_step = int(re.findall(r"Learning iteration\s+(\d+)/", text)[-1]) - events[0].step
        assert log_step == len(events) - 1
        assert abs(logged - events[log_step].value) < 0.0052
    return curve


def episodes(folder):
    with (folder / "episodes.csv").open(encoding="utf-8") as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert [r["seed"] for r in rows] == list(range(42, 52))
    scenes = []
    with np.load(folder / "paths.npz") as paths:
        for r in rows:
            p = paths[f"episode_{int(r['seed'])}"]
            assert np.isfinite(p).all() and p.shape == (r["steps"] + 1, 9)
            assert 0 < r["steps"] <= 150
            scenes.append(p[0, [0, 1, 2, 6, 7, 8]])
            distance = np.linalg.norm(p[-1, :3] - p[-1, 6:])
            assert np.isclose(distance, r["final_error_m"])
            assert r["success"] == int(distance < 0.05)
            assert np.isclose(p[:, 2].max(), r["max_z_m"])
            assert r["grasp"] == int(p[:, 2].max() > 0.2)
            # At reset MJX may not have computed the site positions yet.
            assert np.isclose(np.linalg.norm(p[-1, :3]-p[0, :3]), r["displacement_m"])
            assert np.isclose(np.linalg.norm(p[:, :3]-p[:, 3:6], axis=1).min(), r["min_hand_m"])
            for key in ("seed", "steps", "success", "grasp"):
                assert r[key].is_integer()
                r[key] = int(r[key])
            distances = np.linalg.norm(p[1:, :3] - p[1:, 3:6], axis=1)
            r["closest_m"] = distances.min()
            near = np.flatnonzero(distances < .012)
            r["first_near_step"] = int(near[0]) + 1 if near.size else None
            r["near_steps"] = int(near.size)
            r["max_displacement_m"] = np.linalg.norm(p[1:, :3] - p[0, :3], axis=1).max()
            r["hand_travel_m"] = np.linalg.norm(np.diff(p[1:, 3:6], axis=0), axis=1).sum()
    return rows, np.asarray(scenes)


def collect():
    summary, curves, evaluations = [], {}, {}
    for name, count in RUNS.items():
        folder = SOURCE / name
        run = check_config(name)
        checkpoint = folder / f"model_{count-1}.pt"
        assert checkpoint.stat().st_size > 0
        assert max(int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt")) == count-1
        curve = curves[name] = training_curve(folder, count)
        rows, scenes = episodes(folder)
        evaluations[name] = rows
        if not summary:
            reference = scenes
        np.testing.assert_array_equal(reference, scenes)
        mean = curve[-1]["mean_reward"]
        sr = int(sum(r["success"] for r in rows))
        if (folder / "inference.log").is_file():
            log = (folder / "inference.log").read_text(encoding="utf-8")
            assert log.strip().endswith(f"success rate = {sr}/10") and checkpoint.name in log
        change = CHANGES[name]
        code = f"env_cfg.reward_config.scales.{change[0]} = {change[1]}" if change else "—"
        extra = "--max_iters 500 " if count == 500 else ""
        stats = {k: np.mean([r[k] for r in rows]) for k in (
            "final_error_m", "max_z_m", "closest_m", "displacement_m", "hand_travel_m")}
        metric = OBSERVATIONS[name]
        labels = {"max_z_m": "пиковая высота центра куба",
                  "closest_m": "минимальная дистанция от захвата до куба",
                  "displacement_m": "итоговое смещение куба"}
        note = f"В среднем {labels[metric]} — {100 * stats[metric]:.2f} см."
        row = dict(name=name, code=code, command=f"python3 train.py {extra}--exp_name {name}",
                   mean_reward=mean, successes=sr, episodes=10, sr=f"{sr}/10",
                   delta_reward=mean-summary[0]["mean_reward"] if summary else 0,
                   delta_successes=sr-summary[0]["successes"] if summary else 0,
                   delta_sr_pp=10*(sr-summary[0]["successes"]) if summary else 0,
                   source="TensorBoard + paths.npz", iterations=count, last_tb_step=curve[-1]["iteration"],
                   seconds=run["seconds"], lifts=int(sum(r["grasp"] for r in rows)),
                   observation=note, **stats, checkpoint=checkpoint.as_posix(),
                   sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        summary.append(row)
        print(name, round(mean, 2), sr, round(run["seconds"], 1))
    OUT.mkdir(exist_ok=True, parents=True)
    save_table(OUT / "summary.csv", summary)
    for filename, series in (("learning", curves), ("evaluation", evaluations)):
        save_table(OUT / f"{filename}.csv",
                   [dict(name=name, **row) for name, data in series.items() for row in data])
    return summary, curves, evaluations


def charts(summary, curves, evaluations):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "text.color": "#142b42", "axes.labelcolor": "#3e5569",
                         "xtick.color": "#526779", "ytick.color": "#526779",
                         "xtick.major.size": 0, "ytick.major.size": 0})
    fig, axes = plt.subplots(5, 1, figsize=(11, 9), sharex=True)
    fig.subplots_adjust(left=.1, right=.95, top=.86, bottom=.08, hspace=.65)
    fig.text(.055, .947, "Как менялась награда в ходе обучения", weight="bold", fontsize=18)
    fig.text(.055, .912, "Светлая линия — исходные значения, тёмная — среднее за 25 точек. Шкалы по вертикали различаются.")
    for ax, item, color in zip(axes, summary, COLORS):
        name = item["name"]
        x = [r["iteration"] for r in curves[name]]
        y = [r["mean_reward"] for r in curves[name]]
        ax.grid(axis="both", color="#e4ebf1")
        ax.plot(x, y, color=color, alpha=.34, lw=1)
        ax.plot(x[24:], np.convolve(y, np.ones(25)/25, mode="valid"), color=color, lw=1.8)
        ax.scatter(x[-1], y[-1], color=color, s=22, zorder=4)
        ax.set_title(name, loc="left", fontsize=11, weight="bold", color=color)
        ax.set_title(f"Финал  {item['mean_reward']:.2f}", loc="right", fontsize=10)
        ax.set_xlim(0, 1010)
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Номер итерации PPO")
    fig.savefig(OUT / "learning.png", dpi=165)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    fig.subplots_adjust(left=.095, right=.965, top=.78, bottom=.17)
    fig.text(.05, .895, "Как менялась награда при двух бюджетах обучения",
        weight="bold", fontsize=17)
    ax.grid(color="#e4ebf1")
    ax.set_axisbelow(True)
    for name, color, style in [("baseline", COLORS[0], "-"), ("max_iters_500", "#d7651c", "--")]:
        values = curves[name]
        x = [r["iteration"] for r in values]
        y = [r["mean_reward"] for r in values]
        ax.plot(x, y, color=color, lw=1.6, ls=style, label=name)
        ax.scatter(x[-1], y[-1], color=color, s=50, edgecolor="white", zorder=5)
        ax.annotate(f"{y[-1]:.2f}".replace(".", ","), (x[-1], y[-1]), xytext=(-5, -30),
                    textcoords="offset points", ha="right", color=color, weight="bold")
    ax.set(xlabel="Номер итерации PPO", ylabel="Training/mean_reward", xlim=(0, 1010))
    ax.set_ylim(bottom=0)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / "scale.png", dpi=155)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    fig.subplots_adjust(left=.235, right=.94, top=.73, bottom=.16)
    fig.text(.045, .89, "На каком расстоянии от цели остался куб", fontsize=17, weight="bold")
    fig.text(.045, .815, "Каждая точка — один эпизод. Успех засчитывается только левее отметки 5 см.")
    ax.axvspan(0, 5, color="#e3f5e9")
    ax.axvline(5, color="#198456", ls="--", lw=1.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4ebf1")
    for i, (item, color) in enumerate(zip(summary, COLORS)):
        errors = [100*r["final_error_m"] for r in evaluations[item["name"]]]
        ax.scatter(errors, i+np.linspace(-.25,.25,10), color=color, edgecolor="white", s=53)
        ax.text(1.015, i, f"{item['successes']}/10", transform=ax.get_yaxis_transform(),
                va="center", weight="bold")
    ax.set_yticks(range(5), list(RUNS))
    ax.set_xlim(left=0)
    ax.set_ylim(4.55, -.55)
    ax.set_xlabel("Итоговая ошибка, см")
    fig.savefig(OUT / "distance.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    fig.subplots_adjust(left=.08, right=.97, top=.75, bottom=.22, wspace=.23)
    fig.text(.05, .91, "Как рука приближалась к кубу", fontsize=17, weight="bold")
    fig.text(.05, .84, "Медиана по 10 проверочным сценам на каждом шаге. Полосы показывают диапазон от 25-го до 75-го процентиля.")
    for name, color in zip(RUNS, COLORS):
        with np.load(SOURCE / name / "paths.npz") as paths:
            data = [paths[k][1:] for k in paths.files]
        width = max(len(p) for p in data)
        p = np.stack([np.pad(arr, ((0, width-len(arr)),(0,0)),
                             constant_values=np.nan) for arr in data])
        series = (np.linalg.norm(p[:, :, :3]-p[:, :, 3:6], axis=2),
                  np.linalg.norm(p[:, :, :3]-p[:, :1, :3], axis=2))
        for ax, values in zip(axes, series):
            low, med, high = np.nanpercentile(values * 100, [25, 50, 75], axis=0)
            t = np.arange(1, width+1) * .02
            ax.fill_between(t, low, high, color=color, alpha=.10, linewidth=0)
            ax.plot(t, med, label=name, color=color, lw=1.8,
                    ls="--" if name in ("max_iters_500","no_gripper_box") else "-")
    for ax, title in zip(axes, ["Расстояние от захвата до куба, см", "Смещение куба от первого шага, см"]):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_axisbelow(True)
        ax.grid(color="#e4ebf1")
        ax.set_xlim(0, 3)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Время, с")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=5, frameon=False, bbox_to_anchor=(.5, .012), fontsize=9)
    fig.savefig(OUT / "behavior.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(left=.075, right=.97, top=.73, bottom=.22, wspace=.23)
    fig.text(.05, .91, "От подхода к кубу до подъёма", fontsize=17, weight="bold")
    fig.text(.05, .84, "Тонкие линии показывают отдельные эпизоды, толстые — медиану по десяти сценам.")
    for name, color in [("baseline", COLORS[0]), ("box_target_strong", COLORS[2])]:
        with np.load(SOURCE / name / "paths.npz") as paths:
            traces = [paths[k][1:] for k in paths.files]
        for j, ax in enumerate(axes):
            values = np.full((len(traces), 150), np.nan)
            for i, trace in enumerate(traces):
                y = np.linalg.norm(trace[:, :3] - trace[:, 3:6], axis=1) if j == 0 else trace[:, 2]
                values[i, :len(y)] = y * 100
            x = np.arange(1, 151) * .02
            ax.plot(x, values.T, lw=.9, alpha=.25, color=color)
            valid = np.any(np.isfinite(values), axis=0)
            ax.plot(x[valid], np.nanmedian(values[:, valid], axis=0), lw=2.2, color=color, label=name)
    for ax, title, cutoff in zip(axes, ["Расстояние от захвата до куба, см", "Высота центра куба, см"], [1.2, 20]):
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_axisbelow(True)
        ax.grid(color="#e4ebf1")
        ax.axhline(cutoff, color="#a04d1a", ls="--", lw=1.2)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Время, с")
    axes[0].set_xlim(0, .6)
    axes[1].set_xlim(0, 3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=2, frameon=False, bbox_to_anchor=(.5, .012))
    fig.savefig(OUT / "approach.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    SOURCE, OUT = args.source, args.out
    if not __debug__:
        raise RuntimeError("Run without -O to keep consistency checks enabled")
    charts(*collect())
