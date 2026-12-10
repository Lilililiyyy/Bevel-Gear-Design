"""从公开 SI 数组复核 17/47 弧齿副两档瞬时压力。"""

import json
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results" / "contact_grid_refinement" / "data"


def verify_tooth(data, prefix, shape, spacing, summary):
    """复核原格覆盖、有效面积和法向载荷，数组排列为 [y,x]。"""
    pressure = data[f"{prefix}_pressure_pa"]
    force = data[f"{prefix}_force_n"]
    area = data[f"{prefix}_area_m2"]
    valid = data[f"{prefix}_valid"]
    active = data[f"{prefix}_active"]
    known = data[f"{prefix}_known"]
    if any(array.shape != shape for array in (pressure, force, area, valid, active, known)):
        raise ValueError(f"{prefix} 的压力格字段形状不一致")
    if any(mask.dtype.kind != "b" for mask in (valid, active, known)):
        raise ValueError(f"{prefix} 的覆盖和承载掩码须为布尔数组")
    if np.any(active & ~valid) or np.any(valid & ~known) or not np.array_equal(active, force > 0):
        raise ValueError(f"{prefix} 的承载格与已求解区域不一致")
    if any(not np.isfinite(a).all() or np.any(a < 0) or np.any(a[~valid] != 0)
           for a in (pressure, force, area)):
        raise ValueError(f"{prefix} 的压力、力或面积包含无效值")
    if np.any(area[valid] <= 0) or np.any(area[valid] > np.prod(spacing) * (1 + 2e-10)):
        raise ValueError(f"{prefix} 的有效投影面积超出矩形格面积范围")
    np.testing.assert_allclose(force, pressure * area, rtol=2e-10, atol=1e-9,
                               err_msg=f"{prefix} 的原压力乘有效面积与法向力不符")
    for axis, size, step in zip("xy", reversed(shape), spacing):
        edges = data[f"{prefix}_{axis}_edges_m"]
        if edges.shape != (size + 1,) or not np.isfinite(edges).all():
            raise ValueError(f"{prefix} 的 {axis} 格边坐标不完整")
        np.testing.assert_allclose(np.diff(edges), step, rtol=2e-12, atol=0,
                                   err_msg=f"{prefix} 的 {axis} 格距与摘要不符")

    values = dict(peak_pressure_pa=float(pressure.max()), total_force_plane_n=float(force.sum()),
                  contact_area_plane_m2=float(area[active].sum()), active_cell_count=int(active.sum()))
    verify_values(values, summary, prefix)
    return values


def verify_values(values, summary, label):
    for key, value in values.items():
        if key == "active_cell_count":
            if value != summary[key]:
                raise ValueError(f"{label} 的承载格数与摘要不符")
        else:
            np.testing.assert_allclose(value, summary[key], rtol=2e-10, atol=0,
                                       err_msg=f"{label} 的 {key} 与摘要不符")


def main():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    with np.load(RESULTS / "pressure_grid_SI.npz", allow_pickle=False) as data:
        for name in ("halfspace", "fe"):
            method = summary["methods"][name]
            for level in ("baseline", "refined"):
                run = method["runs"][level]
                shape = tuple(run["grid_shape_yx"])
                spacing = run["grid_spacing_m"]
                results = []
                for tooth, key in (("-1", "minus1"), ("0", "0")):
                    prefix = f"{name}_{level}_tooth_{key}"
                    results.append(verify_tooth(data, prefix, shape, spacing, run["per_tooth"][tooth]))
                totals = {key: (max if key == "peak_pressure_pa" else sum)(row[key] for row in results)
                          for key in results[0]}
                verify_values(totals, run, f"{name}/{level}")
                print(f"{name}/{level}  峰压 {totals['peak_pressure_pa'] * 1e-9:.6f} GPa  "
                      f"承载面积 {totals['contact_area_plane_m2'] * 1e6:.6f} mm²  "
                      f"法向合力 {totals['total_force_plane_n']:.6f} N  "
                      f"承载格 {totals['active_cell_count']}")


if __name__ == "__main__":
    main()
