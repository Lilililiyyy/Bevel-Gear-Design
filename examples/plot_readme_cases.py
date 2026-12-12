"""重绘中文 README 案例图。新写的后处理脚本，只读取已有案例结果。"""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
from bevel_gear.contact_composite import load_triangle_pressure_map, _draw_geometry


RESULTS = ROOT / "examples" / "results"
NOMINAL = RESULTS / "spiral_17_47"
RELIEVED = RESULTS / "relieved_contact"
INK, MUTED, GRID = "#132F45", "#496378", "#DCE5EC"
BLUE, OCHRE, TEAL = "#186993", "#B3541A", "#057C74"
PRESSURE = LinearSegmentedColormap.from_list(
    "pressure", ["#EAF0F5", "#FFDEA0", "#FA9657", "#DC493A", "#A11E42", "#530E35"]
)


def style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei")
    chinese = next((f for f in fonts if f in installed), None)
    if not chinese:
        raise RuntimeError("重绘前请安装中文字体，例如思源黑体。")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", chinese], "font.size": 11, "text.color": INK,
        "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.labelsize": 10.5,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 7, "ytick.major.pad": 7, "grid.color": GRID,
        "grid.linewidth": .7, "legend.frameon": False, "svg.fonttype": "none",
    })


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / (name + ".png"), dpi=240, facecolor="white")
    plt.close(fig)


def overview(straight, spiral, output):
    """用同一视角展示两对真实装配。每个视图独立缩放，不能从图中量取尺寸。"""
    from plot_readme_assembly import render

    fig = plt.figure(figsize=(10, 3.68))
    for i, (source, label) in enumerate(((straight, "直齿锥齿轮   16 / 32 齿"),
                                        (spiral, "弧齿锥齿轮   17 / 47 齿"))):
        ax = fig.add_axes([.015 + .5*i, .15, .47, .82])
        ax.imshow(render(source, bool(i)), interpolation="lanczos")
        ax.set_axis_off()
        fig.text(.25 + .5*i, .088, label, ha="center", va="center", weight="bold", size=13)
    save(fig, output, "assemblies")


def title(fig, x, letter, text):
    fig.text(x, .91, letter, color=BLUE, size=14, weight="bold", va="center")
    fig.text(x + .03, .91, text, size=13, weight="bold", va="center")


def horizontal(ax, labels, values, colors, fmt, ticks, limit):
    y = np.arange(len(labels))
    ax.barh(y, values, height=.42, color=colors)
    ax.set_yticks(y, labels)
    ax.set_xticks(ticks)
    ax.set(xlim=(0, limit), ylim=(len(labels) - .45, -.55))
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    for i, value in enumerate(values):
        ax.annotate(fmt.format(value), (value, i), xytext=(6, 0),
                    textcoords="offset points", va="center", weight="bold", fontsize=11)


def straight_case(workflow, output):
    """C01 的力保留小轮局部坐标。各项安全系数须先除以本项下限再比较。"""
    data = json.loads(workflow.read_text(encoding="utf-8-sig"))
    geom = data["geometry"]["inputs"]
    if (geom["pinion_teeth"], geom["wheel_teeth"]) != (16, 32) or data["kind"] != "straight":
        raise ValueError("C01 需要 16/32 直齿案例的 workflow.json")
    forces = [data["forces"][f"pinion_{k}_n"] for k in ("tangential", "radial", "axial")]
    ratings = {r["quantity"]: r["safety_factor"] / r["minimum_safety"]
               for r in data["strength_assessment"]["rows"]}
    ratios = [ratings[k] for k in ("H", "F1", "F2")]
    fig = plt.figure(figsize=(10, 2.95))
    title(fig, .025, "a", "小轮啮合力  /  N")
    title(fig, .526, "b", "安全系数与要求下限之比")
    left = fig.add_axes([.098, .18, .36, .57])
    right = fig.add_axes([.625, .18, .355, .57])
    horizontal(left, ["切向", "径向", "轴向"], forces, BLUE, "{:,.1f}", [0, 500, 1000, 1500], 1950)
    colors = [OCHRE if x == min(ratios) else TEAL for x in ratios]
    horizontal(right, ["接触", "小轮齿根", "大轮齿根"], ratios, colors, "{:.2f}",
               [0, 1, 2, 3], 3.8)
    right.axvline(1, ls="--", lw=1.25, color=INK)
    right.text(1, -.64, "要求下限", ha="center", va="bottom", fontsize=9.5)
    save(fig, output, "c01_straight")


def nominal_case(output):
    """C02 的标准应力差使用 Pa，分载图直接画 25 个离散角度的原始比例。"""
    stresses = {r["result_path"]: float(r["signed_error"])
                for r in rows(NOMINAL / "04_strength_benchmark.csv") if r["result_path"]}
    diffs = [stresses["standard_rating.stress_pa." + k] for k in ("H", "F1", "F2")]
    shares = {}
    for row in rows(NOMINAL / "08_load_sharing_equilibrium.csv"):
        if row["kind"] == "pair" and row["converged"] == "True":
            shares[float(row["driver_rad"]), int(row["tooth_offset"])] = float(row["fraction"])
    angles = sorted({a for a, _ in shares})
    y = np.array([[shares[a, k] for a in angles] for k in (1, 0, -1)])
    if len(angles) != 25 or not np.allclose(y.sum(axis=0), 1, rtol=0, atol=1e-10):
        raise ValueError("C02 缺少相位或分载比例之和不为 1")
    fig = plt.figure(figsize=(10, 3.5))
    title(fig, .025, "a", "标准应力差  /  Pa")
    title(fig, .47, "b", "齿对分载比例")
    fig.text(.055, .782, "项目复算值减去 MASTA 参照值", color=MUTED, size=10)
    left = fig.add_axes([.124, .21, .285, .49])
    left.hlines(range(3), 0, diffs, lw=3, color=BLUE)
    left.scatter(diffs, range(3), s=55, color=BLUE, clip_on=False)
    for i, value in enumerate(diffs):
        left.annotate(f"{value:+.2f}", (value, i), xytext=(7, 0),
                      textcoords="offset points", va="center", weight="bold")
    left.set(xlim=(0, 90), ylim=(2.5, -.5), xticks=[0, 20, 40, 60, 80])
    left.set_yticks([0, 1, 2], ["接触", "小轮齿根", "大轮齿根"])
    left.spines["bottom"].set_visible(False)
    left.grid(axis="x")
    ax = fig.add_axes([.538, .21, .438, .49])
    x = np.degrees(angles)
    bottom = np.zeros(len(x))
    for values, k, color in zip(y, ("+1", "0", "−1"), (TEAL, BLUE, "#DC843F")):
        ax.bar(x, values, bottom=bottom, width=.88 * np.diff(x).min(),
               color=color, label="齿对 " + k)
        bottom += values
    ax.set(xlim=(-11.2, 11.2), ylim=(0, 1), xticks=[-10, -5, 0, 5, 10],
           yticks=[0, .25, .5, .75, 1], xlabel="小轮相位（°）")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=3,
              handlelength=1.2, handletextpad=.5, columnspacing=1.5, fontsize=10)
    save(fig, output, "c02_nominal")


def response(output):
    """C03 九相位总受载 TE 与切线刚度。保留实际采样点，不补点或平滑。"""
    data = rows(RELIEVED / "native_te_stiffness_SI.csv")
    x = np.degrees([float(r["driving_angle_rad"]) for r in data])
    series = [
        ("a", "总受载传动误差  /  μrad", "total_loaded_te_rad", 1e6, BLUE),
        ("b", "从动轴切线刚度  /  (kN·m/rad)", "follower_tangent_stiffness_nm_per_rad", .001, OCHRE),
    ]
    fig = plt.figure(figsize=(10, 3.35))
    for i, (letter, heading, field, scale, color) in enumerate(series):
        title(fig, .025 + .50*i, letter, heading)
        ax = fig.add_axes([.091 + .485*i, .225, .394, .555])
        y = np.array([float(r[field]) for r in data]) * scale
        ax.plot(x, y, lw=2, color=color, marker="o", markersize=7, markeredgecolor="white")
        for j, dy in ((np.argmax(y), 11), (np.argmin(y), -14)):
            label = f"{y[j]:.2f}".replace("-", "−")
            ax.annotate(label, (x[j], y[j]), xytext=(0, dy), textcoords="offset points",
                        color=color, ha="center", va="center", weight="bold", fontsize=10.5)
        ax.margins(y=.24)
        ax.set(xlim=(-11.75, 11.75), xticks=[-10, -5, 0, 5, 10], xlabel="小轮相位（°）")
        ax.grid(axis="y")
        ax.axvline(0, color=GRID, lw=1, ls="--", zorder=0)
    save(fig, output, "c03_response")


def pressure_axes(fig, letter, x, y, text, peak):
    """两种算例使用相同色阶。标题数字取当前显示数组的最大值。"""
    fig.text(x, y+.24, letter, size=13, color=BLUE, weight="bold")
    fig.text(x+.026, y+.24, text, size=11.5, weight="bold")
    fig.text(x+.409, y+.24, f"{peak:,.0f} MPa", ha="right", size=10.5,
             color="#971E3D", weight="bold")
    return fig.add_axes([x, y, .41, .204])


def pressure_key(fig, note):
    fig.text(.22, .081, "法向压力  /  MPa", ha="right", va="center", size=10)
    cax = fig.add_axes([.245, .066, .515, .028])
    mappable = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1300), cmap=PRESSURE)
    bar = fig.colorbar(mappable, orientation="horizontal", ticks=[0, 250, 500, 750, 1000, 1300], cax=cax)
    bar.outline.set_visible(False)
    bar.ax.tick_params(pad=4, labelsize=9.5)
    fig.text(.805, .081, note, ha="left", va="center", size=10, color=MUTED)


def pressure_map(output):
    """C03 仅重排随附的工程显示场。用源三角域区分未知位置、零压和齿面外。"""
    fields = np.load(RELIEVED / "data" / "17_contact_composite_SI.npz")
    report = json.loads((RELIEVED / "data" / "17_contact_composite_display.json").read_text("utf-8-sig"))
    fig = plt.figure(figsize=(10, 5.2))
    titles = ("半解析 · 瞬时", "半解析 · 129 相位最大值",
              "整轮 FE · 瞬时恢复", "整轮 FE · 插值最大值")
    for i, (p, label, info) in enumerate(zip(fields["pressure_pa"], titles, report["panels"])):
        path = RELIEVED / f"{info['method']}_{info['kind']}_triangle_pressure.json.gz"
        source = load_triangle_pressure_map(path, recompute=False)
        if not np.isclose(p.max(), info["display_peak_pressure_pa"]):
            raise ValueError("压力显示场与记录峰值不一致")
        ax = pressure_axes(fig, "abcd"[i], .079 + .49*(i%2), .70 - .40*(i//2), label, p.max()*1e-6)
        _draw_geometry(ax, source["outline_geometry"], facecolor=PRESSURE(0.), edgecolor="none")
        plot = ax.pcolormesh(fields["x_m"]*1000, fields["y_m"]*1000,
                             np.ma.masked_where(~fields["flank_mask"], p)*1e-6,
                             cmap=PRESSURE, shading="nearest", vmin=0, vmax=1300)
        plot.set_clip_path(ax.patches[-1])
        _draw_geometry(ax, source["outline_geometry"], facecolor="none", edgecolor="#89A2B5", lw=.7)
        _draw_geometry(ax, source["unknown_geometry"], facecolor="#DADEE2",
                       edgecolor="#67747F", hatch="////", lw=.35)
        ax.set(xlim=(0, 30), ylim=(-2, 5), yticks=[-2, 0, 2, 4])
        if not i % 2:
            ax.set_ylabel("齿高位置  /  mm")
        if i >= 2:
            ax.set_xlabel("齿宽位置  /  mm")
    pressure_key(fig, "▧  未知区域")
    save(fig, output, "c03_pressure")


def refinement(output):
    """C04 参考齿对的原始 P0 格均压。按数组 [y, x] 及真实边界作图，窄向放大。"""
    archive = np.load(RESULTS / "contact_grid_refinement/data/pressure_grid_SI.npz")
    fig = plt.figure(figsize=(10, 5.2))
    for i in range(4):
        method, angle = ("halfspace", "半解析  +2.647°") if i < 2 else ("fe", "整轮 FE  0°")
        level, name = ("baseline", "基准") if i % 2 == 0 else ("refined", "加密")
        prefix = f"{method}_{level}_tooth_0_"
        x, y = [archive[prefix + k + "_edges_m"]*1e3 for k in ("x", "y")]
        valid = archive[prefix + "valid"]
        field = np.ma.masked_where(~valid, archive[prefix + "pressure_pa"]*1e-6)
        ax = pressure_axes(fig, "abcd"[i], .084 + .484*(i%2), .70 - .40*(i//2),
                           f"{angle} · {name}", field.max())
        ax.pcolormesh(x, y, field, shading="flat", vmin=0, vmax=1300, cmap=PRESSURE)
        if i < 2:
            ax.set(xlim=(-3, 4.6), ylim=(-1, .6), yticks=[-1, -.5, 0, .5])
        else:
            ax.set(xlim=(-3, 7.5), ylim=(-.4, .3), yticks=[-.4, -.2, 0, .2])
            ax.set_xlabel("长向位置  /  mm")
        if not i % 2:
            ax.set_ylabel("窄向位置  /  mm")
        # 局部窗口仅展示有效面元，并保留参考齿对的全部承载格。
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        visible = ((x[1:] > xmin) & (x[:-1] < xmax)
                   & ((y[1:] > ymin) & (y[:-1] < ymax))[:, None])
        if not valid[visible].all() or archive[prefix + "active"][~visible].any():
            raise ValueError("局部窗口包含无效格或遗漏承载格")
    pressure_key(fig, "齿对 0 · 窄向放大")
    save(fig, output, "c04_refinement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--straight", type=Path, required=True, help="16/32 直齿案例的 workflow.json")
    parser.add_argument("--spiral-cad", type=Path, help="修缘弧齿建模目录。提供后还需直齿 CAD 结果以绘制装配图")
    parser.add_argument("--output", type=Path, required=True, help="重绘图表的输出目录")
    args = parser.parse_args()
    style()
    straight_case(args.straight, args.output)
    nominal_case(args.output)
    response(args.output)
    pressure_map(args.output)
    refinement(args.output)
    if args.spiral_cad:
        overview(args.straight.parent, args.spiral_cad, args.output)


if __name__ == "__main__":
    main()
