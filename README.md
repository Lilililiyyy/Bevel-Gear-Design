# Bevel Gear Design

[中文](README.md) · [English](README.en.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/) [![许可证](https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg)](LICENSE) [![版本](https://img.shields.io/badge/version-0.10.0-blue)](#更新与计划)

用于直齿和弧齿锥齿轮的 Python 设计计算工具，适用于零偏置相交轴传动。给定齿轮副参数和载荷，可校核几何与强度、生成三维模型，并分析一个齿距内的分载、接触压力、传动误差和从动轴扭转刚度。

![16/32 直齿与 17/47 修缘弧齿锥齿轮副的无载相切装配，铜色为小轮，蓝色为大轮，两图独立缩放](examples/results/readme/assemblies.png)

[设计能力](#设计能力) · [安装与使用](#安装与使用) · [案例与模块覆盖](#工程案例应用验证) · [图表复现](#图表复现) · [相关文档](#相关文档) · [更新与计划](#更新与计划) · [开源许可证](#开源许可证)

<a name="计算能力"></a>

## 设计能力

| 设计任务 | 可获得的结果 |
| --- | --- |
| 确定尺寸与载荷 | 计算节锥、外端／中点／内端尺寸、齿厚、齿高和重合度，分解两轮的切向、径向和轴向啮合力。 |
| 校核接触与齿根强度 | 按已实现的 ISO 10300 B1/B2、AGMA 2003 或独立的 2014 名义应力计算方法，求应力和安全系数。部分评级分支支持容量与寿命计算。 |
| 生成齿面与整轮 | 建立直齿球面渐开线或弧齿刀盘展成齿面，生成齿根过渡、带孔整轮与装配，导出 STEP/BREP。 |
| 检查无载接触（TCA） | 在有限工作面上求首触位置、接触轨迹和无载传动误差（TE）。 |
| 分析承载接触（LTCA） | 局部半解析法给出压力和局部闭合量。弧齿整轮有限元（FE）计入齿体、轮体及跨齿柔度，求齿对分载、压力、总受载 TE 和从动轴切线扭转刚度。 |

<a name="适用范围"></a>

> [!NOTE]
> 接触模型采用无摩擦、准静态、小变形线弹性假设。整轮 FE 案例固定两轮孔壁，未计入轴承、箱体、润滑、温升及动力学效应。直齿采用工程齿根连接，统一承载入口限 `right` 工作侧和正向参数轴扭矩。当前不覆盖准双曲面齿轮。[模型与适用范围](docs/model.md)

<a name="安装与调用"></a>

## 安装与使用

需要 Python 3.10 或更新版本。下载仓库后，在项目根目录运行。名义几何、啮合力和标准强度只需 Python 标准库。

**复算 17/47 弧齿副。** 以下命令算到强度阶段，并逐项比对随附的 MASTA 参照值。无需安装 CAD 软件或启动外部求解器。

```bash
python -m pip install -e .
python examples/run_spiral_workflow.py examples/spiral_17_47_case.json --reference examples/spiral_17_47_reference.json --through strength --output output/strength
```

在 `output/strength/` 查看展开后的输入 `inputs.json` 和计算结果 `workflow.json`。本例终端的三个标志均应为 `true`。

| 终端标志 | 含义 | 在 `workflow.json` 中查看 |
| --- | --- | --- |
| `analysis_completed` | 是否完成指定阶段 | `completed_stages` |
| `design_meets_stress_targets` | 接触和两轮齿根安全系数是否达到给定下限 | `strength_assessment.rows` |
| `reference_comparison` | 同一输入下的参照字段是否在容差内 | `masta_benchmark`，未提供参照时终端显示 `null` |

**换成自己的齿轮副。** 复制 [16/32 直齿](examples/straight_16_32_case.json) 或 [17/47 弧齿](examples/spiral_17_47_case.json) 输入，保留弧齿制造文件 `request_file` 的相对路径。更改工况后去掉 `--reference` 及其文件路径。只校核强度时保留 `--through strength`，否则脚本默认继续运行到 LTCA。

公开接口的长度、角度、力、应力、扭矩和扭转刚度分别使用 m、rad、N、Pa、N·m 和 N·m/rad，带 `rpm` 的转速字段用 r/min。17/47 案例的名义扭矩填正幅值 64 N·m，接触分析用 `ltca_torque_sign = -1` 指定制动侧的 −64 N·m。[单位与符号](docs/api.md#单位与符号)

<details>
<summary>用 Python 读取应力和安全系数</summary>

```python
from bevel_gear.workflow import analyze_bevel_case, load_bevel_case

case = load_bevel_case("examples/spiral_17_47_case.json")
result = analyze_bevel_case(case, "output/design", through="strength")
for row in result["strength_assessment"]["rows"]:
    stress_mpa = row["calculated_stress_pa"] / 1e6
    print(f"{row['quantity']} {stress_mpa:.3f} MPa，安全系数 {row['safety_factor']:.3f}")
```

`H`、`F1`、`F2` 依次表示接触、小轮齿根和大轮齿根。

</details>

<details>
<summary>按需安装绘图、建模与接触计算依赖</summary>

仅需图表时安装 `python -m pip install -e ".[plots]"`。在弧齿对标命令末尾加 `--plots`，中英文图表和数值表分别写入 `output/strength/figures/` 下的 `zh/`、`en/` 和 `data/`。

如需建模和接触计算，先安装可选依赖，再检查九相位 FE 输入。请使用尚不存在的输出目录。

```bash
python -m pip install -e ".[ltca,plots,render3d]"
python examples/run_native_fe_case.py examples/spiral_17_47_relieved_native_fe_cycle9_case.json --through plan --output output/fe_plan
```

`plan` 只生成 `output/fe_plan/case_plan.json`。完整求解还需配置稀疏求解器、内存和缓存目录，详见[九相位计算流程](docs/native_cycle9.md)。

</details>

## 工程案例应用验证

| 功能与验证模块 | [C01 直齿 16/32](#c01) | [C02 名义弧齿 17/47](#c02) | [C03 修缘弧齿 17/47](#c03) | [C04 压力格加密](#c04) |
| --- | :---: | :---: | :---: | :---: |
| 名义几何与啮合力 | ✅ | ✅ | — | — |
| 齿面、齿根与整轮装配 | ✅ | ✅ | ✅ | — |
| 接触与齿根强度 | ✅ | ✅ | — | — |
| MASTA 几何与强度对标 | — | ✅ 129 项 | — | — |
| 无载首触与 TCA | ✅ 9 相位 | ✅ 25 相位 | 🟡 2 相位 | — |
| 整轮有限元承载接触 | ✅ 9 相位 | ✅ 面片法 | ✅ 2 相位复核 | ✅ 0° |
| 局部半解析承载接触 | — | — | ✅ 129 相位 | ✅ +2.647° |
| 各齿对载荷 | ✅ | ✅ | ✅ | ✅ |
| 周期 TE 与切线刚度 | 🟡 9 相位 | ✅ 25 相位 | 🟡 9 相位 | — |
| 同网格几何与弹性 TE 分解 | — | — | 🟡 2 相位 | — |
| 瞬时压力分布 | — | — | ✅ | ✅ |
| 周期最大压力分布 | — | — | 🟡 离散采样 | — |
| 压力格加密对照 | — | — | — | ✅ 两档 |

✅ 已完成本例所列计算或校核。🟡 仅覆盖部分相位或受显示、验收条件限制。— 本例未涉及该模块。标记描述案例覆盖范围，数值收敛与实物试验需另行验证。

<a name="c01"></a>

### C01 16/32 直齿锥齿轮的装配、载荷与强度

[直齿副](examples/straight_16_32_case.json)的轴交角为 90°，外端端面模数为 4 mm，齿宽为 20 mm。小轮以 1,500 r/min 传递 40 N·m 扭矩，切向力为 **1,453.07 N**。三项强度校核均达到本例要求，接触安全系数为要求下限的 **1.82 倍**，相对裕量最小。

首页左图按[内外端背锥](docs/model.md#直齿轮坯与齿宽)限定齿宽。回读 STEP 后，小轮和大轮的外端齿顶直径分别为 **72.837 mm** 和 **130.987 mm**，两轮内外端的齿顶、齿根尺寸均与设计值一致。从 −11.25° 到 +11.25°，每隔 2.8125° 检查一次无载装配，9 个位置均未检出实体重叠。该检查只覆盖所列离散位置。

![左图为小轮切向、径向和轴向力，右图按各自下限比较三项安全系数，虚线表示恰好达标](examples/results/readme/c01_straight.png)

| 校核项 | 应力（MPa） | 设计应力限值（MPa） | 安全系数 | 要求下限 |
| --- | ---: | ---: | ---: | ---: |
| 接触 | 747.236 | 1,500 | 2.007 | 1.10 |
| 小轮齿根 | 106.214 | 450 | 4.237 | 1.50 |
| 大轮齿根 | 100.101 | 450 | 4.495 | 1.50 |

应力限值由案例指定，本次校核未计算疲劳寿命。复算后可在 `output/straight/workflow.json` 的 `forces` 和 `strength_assessment.rows` 中查看明细。

```bash
python examples/run_spiral_workflow.py examples/straight_16_32_case.json --through strength --output output/straight
```

复核整轮承载接触时，安装 `.[ltca]` 并将上面的 `--through strength` 换成 `--through ltca`。40 N·m 下 9 个相位均求解收敛。可在 `ltca.results` 中查看齿对分载、TE 和刚度。当前网格尚未验证局部峰压及周期响应的收敛性。

<a name="c02"></a>
<a name="1747-弧齿锥齿轮案例"></a>

### C02 17/47 名义弧齿副的强度对标与齿对分载

[名义弧齿副](examples/spiral_17_47_case.json)的轴交角为 90°，中点螺旋角为 35°，外端端面模数为 4 mm，大轮外端节径为 188 mm，齿宽为 29.988 mm。按[入门命令](#安装与使用)以小轮扭矩幅值 64 N·m、转速 1,500 r/min 复算，**47 项几何和 82 项强度字段均在各自容差内**。

![左图为三项标准应力与 MASTA 参照值之差，右图为名义齿面有限元计算的 25 相位齿对分载比例](examples/results/readme/c02_nominal.png)

左图用 Pa 显示差值，表中应力用 MPa。右图来自[名义齿面的独立 FE 计算](examples/results/spiral_17_47/summary.json)。每根柱代表一个求解相位，齿对编号为相对参考齿的偏移。小轮相位为 0° 时，齿对 0 和 −1 分别承担 **67.46%** 和 **32.54%** 的载荷。

| 校核项 | MASTA 参照（MPa） | 项目复算（MPa） | 项目安全系数 | 要求下限 |
| --- | ---: | ---: | ---: | ---: |
| 接触 | 759.052842 | 759.052842 | 1.976 | 1.10 |
| 小轮齿根 | 186.127367 | 186.127384 | 2.418 | 1.50 |
| 大轮齿根 | 218.430428 | 218.430495 | 2.060 | 1.50 |

安全系数按与 C01 相同的设计应力限值计算。大轮齿根的安全系数为下限的 **1.37 倍**，相对裕量最小。MASTA 对标仅覆盖名义几何与标准强度，分载和局部压力另行计算。

[参照输入与容差](examples/spiral_17_47_reference.json) · [几何差值](examples/results/spiral_17_47/03_geometry_benchmark.csv) · [强度差值](examples/results/spiral_17_47/04_strength_benchmark.csv) · [无载首触](examples/results/spiral_17_47/05_unloaded_tca.csv) · [TE 与刚度](examples/results/spiral_17_47/07_te_stiffness_cycle.csv) · [逐齿对分载](examples/results/spiral_17_47/08_load_sharing_equilibrium.csv)

<a name="c03"></a>

### C03 17/47 修缘弧齿副的接触与传动误差

[修缘模型](examples/spiral_17_47_relieved_contact_design.json)沿用 C02 的宏观尺寸。沿齿根到齿顶将齿廓位置 `v` 归一化为 0 到 1，两轮均从 `v = 0.65` 开始按 C² 连续五次函数修缘，齿顶法向去除量为 30 μm。大轮刀盘直径也从 152.4 mm 改为 146.304 mm，机床设置随之调整，两个案例的差异不能单独归因于修缘。

[整轮、工作面与齿根过渡细节](examples/results/relieved_contact/zh/02_geometry_details.png) · [局部半解析输入](examples/spiral_17_47_relieved_surface_case.json) · [九相位 FE 输入](examples/spiral_17_47_relieved_native_fe_cycle9_case.json)

#### 一个齿距内的受载响应

小轮扭矩为 −64 N·m，两轮弹性模量为 210 GPa，泊松比为 0.3，孔壁固定。[九相位 FE 数据](examples/results/relieved_contact/native_te_stiffness_SI.csv)给出的总受载 TE 采样峰峰值为 **21.535 μrad**，从动轴切线扭转刚度为 **287.49–296.52 kN·m/rad**。图中标出采样极值，连线仅连接计算点。

![整轮有限元在九个离散相位的总受载传动误差和从动轴切线扭转刚度](examples/results/readme/c03_response.png)

> [!IMPORTANT]
> 九相位原始记录的 `original_accepted` 均为 `False`。最大顶点穿入量约 0.573 μm，满足本例 1 μm 工程显示容差，超过接口默认的 0.2 μm。图表保留原验收状态，仅用于观察变化趋势。[容差与采样说明](docs/native_cycle9.md#网格压力格和工程容差)

另在 0° 和 +2.647° 两个相位复核了[整轮接触平衡](examples/results/relieved_contact/clipped_full_gear_validation.json)，并在同一网格、同一安装零位下求无载首触角。这两次计算通过了 1 μm 容差下的接触检查和独立响应复核。[分解方法](docs/native_fe_case.md#同网格无载相切与传动误差) · [首触与分解数据](examples/results/relieved_contact/native_fe_tangency_validation.json)

| 小轮相位 | 无载几何 TE（μrad） | 受载弹性 TE（μrad） | 总受载 TE（μrad） |
| ---: | ---: | ---: | ---: |
| 0° | −0.327 | −668.857 | −669.184 |
| +2.647° | 4.127 | −669.112 | −664.985 |

从 0° 到 +2.647°，总受载 TE 增加了约 4.20 μrad。无载几何项增加约 4.45 μrad，弹性项抵消了其中约 0.25 μrad。

#### 瞬时压力与周期最大压力

左列为小轮相位 0° 时参考齿对的瞬时压力，右列为各材料位置在一个齿距内的最大压力分布。右列的高压区可能来自不同相位，不能用其面积推算同时承载面积。

![共用色标的接触压力图。上排为局部半解析、下排为整轮有限元，左列为瞬时压力、右列为周期最大压力](examples/results/readme/c03_pressure.png)

四图共用 **0–1,300 MPa** 的 `jet` 色标，右上角标注显示网格的峰值。深蓝表示零压，斜线表示未知区域，白色表示齿面以外。齿宽从外端向内端增加，齿高位置沿节锥法向朝齿顶增加。

- **上排**为局部半解析法的 129 个求解相位。该模型不含轮体和跨齿柔度，局部闭合量不能换作整轮总 TE。
- **下排**对整轮 FE 的 9 个求解相位做法向合力守恒恢复，再插值到 129 个显示相位。右下图显示峰值为 **1,118 MPa**，九相位原始采样峰值为 **2,215 MPa**。核查局部峰压请使用[原始压力图](examples/results/relieved_contact/zh/17_contact_composite_raw.png)和[采样数据](examples/results/relieved_contact/comparison_case.json)。[显示方法与限制](docs/contact_pressure_display.md)

<a name="c04"></a>

### C04 代表相位的压力格加密验证

**合力稳定时，局部峰压仍可能明显变化。** 在 C03 的 0° 工况下，保持两轮体网格不变，加密压力格后，实际承载的格数从 144 增至 729。法向合力只减少 0.008 N，原始格均压力的峰值却上升了 **17.18%**。

| 方法与小轮相位 | 长向 × 窄向格距（μm） | 峰压（GPa） | 投影承载面积（mm²） |
| --- | --- | ---: | ---: |
| 局部半解析，+2.647° | 100 × 25 → 50 × 12.5 | 1.073 → 1.072 | 4.618 → 4.563 |
| 整轮 FE，0° | 593.0 × 50 → 150 × 37.7 | 1.069 → 1.253 | 4.270 → 4.125 |

![齿对 0 的原始格均压。上排为半解析法，下排为整轮 FE，左右列分别为基准格和加密格](examples/results/readme/c04_refinement.png)

图中沿用 C03 的 `jet` 色标，放大窄向，展示齿对 0 的原始格均压，未做平滑。表中投影承载面积汇总全部承载齿对。两种方法的相位和局部坐标窗口不同，比较加密效果时请沿同一行从左向右读。

另在 +2.647° 将 FE 窄向格距从 50 μm 减到 25 μm，原始峰压上升 **31.30%**。将合力和面积汇总到原粗格后，峰压反而下降 **6.14%**。[窄向加密记录](docs/native_fe_case.md#窄向压力格敏感性) · [两齿对 FE 格均压图](examples/results/contact_grid_refinement/zh/fe_pressure_p0.png) · [两齿对半解析压力图](examples/results/contact_grid_refinement/zh/halfspace_pressure.png)

安装 `.[plots]` 后运行以下命令，可从 [SI 压力数组](examples/results/contact_grid_refinement/data/pressure_grid_SI.npz) 重算表中四组结果，并与[结果摘要](examples/results/contact_grid_refinement/data/summary.json)核对。

```bash
python examples/check_contact_grid_refinement.py
```

<a name="复现与验证"></a>

## 图表复现

用 C01 的强度结果和仓库随附的 CSV、JSON 与压力数组[重绘五张案例图](examples/plot_readme_cases.py)，无需重新运行大型 FE 分析。生成的 PNG 位于 `output/readme/`。系统需有微软雅黑、思源黑体等中文字体。

```bash
python -m pip install -e ".[plots]"
python examples/run_spiral_workflow.py examples/straight_16_32_case.json --through strength --output output/straight
python examples/plot_readme_cases.py --straight output/straight/workflow.json --output output/readme
```

<details>
<summary>同时生成首页的两副齿轮装配图</summary>

装配图读取各自无载首触姿态下的 CAD 网格。铜色表示小轮，蓝色表示大轮，两图独立缩放。请为修缘弧齿建模指定新目录。

```bash
python -m pip install -e ".[plots,cad,render3d]"
python examples/run_spiral_workflow.py examples/straight_16_32_case.json --through tca --output output/straight_cad
python examples/build_contact_geometry.py examples/spiral_17_47_relieved_contact_design.json --output output/spiral_cad
python examples/plot_readme_cases.py --straight output/straight_cad/workflow.json --spiral-cad output/spiral_cad --output output/readme
```

</details>

<details>
<summary>重绘原版中英文压力图和受载响应</summary>

安装 `.[plots]` 后可复现原版图表。原版压力图各自使用独立色标，受载 TE 用角秒显示。

```bash
python examples/replot_contact_composite.py --output output/contact --lang both
python examples/replot_contact_composite.py --view raw --output output/contact_raw --lang both
python examples/replot_native_response.py --output output/response --lang both
```

</details>

<details>
<summary>复核小型 FE 接触、边界裁切与回归测试</summary>

验证脚本使用两个四面体网格弹性块，独立复核位移、扭矩、能量和刚度。请使用新的输出文件名。

```bash
python -m pip install -e ".[plots,cad]"
python examples/validate_native_contact.py --output output/native_contact_check.json
python examples/validate_native_contact.py --partial-boundary --output output/partial_boundary.json
python -B -m unittest discover -s tests -v
```

[小模型](docs/native_partial_cells.md)中有两个边界裁切格实际承载。17/47 整轮的[两相位验证](docs/native_fe_case.md#1747-弧齿副的两相位验证)中接触斑位于齿面内部，边界裁切格承载数为零。

</details>

<a name="文档与文件组织"></a>

## 相关文档

| 用途 | 入口 |
| --- | --- |
| 接入与复算 | [输入与分阶段命令](docs/examples.md) · [接口、单位与数据布局](docs/api.md) · [已测试的依赖版本](requirements-tested.txt) |
| 计算方法 | [几何、强度与接触公式](docs/model.md) · [整轮 FE 与边界预检](docs/native_fe_case.md) · [边界裁切面元](docs/native_partial_cells.md) |
| 结果复核 | [九相位 FE 案例](docs/native_cycle9.md) · [节点响应与能量复核](docs/native_fe_postprocessing.md) · [压力显示与原始解](docs/contact_pressure_display.md) · [压力格加密](docs/contact_grid_refinement.md) |
| 项目文件 | [计算内核](bevel_gear/) · [输入与运行脚本](examples/) · [案例结果](examples/results/) · [回归测试](tests/) |

<a name="当前版本与后续计划"></a>

## 更新与计划

**当前版本 0.10.0** 支持直齿与弧齿设计、建模、强度及接触分析。近期补充了[边界裁切与载荷映射](docs/native_fe_case.md)、[同网格 TE 分解](docs/native_fe_case.md#同网格无载相切与传动误差)和[代表相位压力格加密](docs/contact_grid_refinement.md)。

局部峰压和连续相位最大值的收敛性仍待核实，尚无接触压力试验对标。建议按以下顺序推进。

| 优先级 | 下一步开发 | 验收时重点检查 |
| --- | --- | --- |
| 1 | 在 0° 和 +2.647° 固定投影窗口，分别加密近表层体网格和压力格，再联合加密。 | 逐档报告原始峰压、同尺度峰压、承载面积、合力和 TE 的变化，区分两类网格的影响。 |
| 2 | 核查各相位局部网格覆盖和验收状态，再将一个齿距的 FE 求解从 9 点加密到 17 点、33 点。 | 对比相邻两档的峰压及所在相位、TE 峰峰值、刚度和齿对分载。逐相位保留未通过的原因。 |
| 3 | 固定刀盘和机床设置，对照 0 与 30 μm 修缘，加入安装偏差和支承柔度，补充边缘承载工况。 | 复核接触斑位置、边界承载和扭矩平衡，再用同工况实测接触印迹与 TE 检验模型。 |

后续还可补充直齿刀具展成齿根与完整工作面接触算例，扩展齿面偏差（ease-off）输入，并用独立压力测量校核局部峰值。

## 开源许可证

本项目按 [AGPL-3.0-only](LICENSE) 发布。如需闭源集成，可[联系作者](https://github.com/Lilililiyyy)获取商业授权。
