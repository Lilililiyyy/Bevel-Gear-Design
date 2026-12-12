"""用两个案例的已装配 CAD 三角网格重绘中文首页。新写的图表脚本，不参与求解。"""

import json

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def assembly(directory, spiral):
    """按无载首触姿态变换零件。统一视角时两轮一起转动，保留装配关系。"""
    if spiral:
        result = read(directory / "geometry_summary.json")
        frames = result["assembly"]["frames"]
    else:
        result = read(directory / "workflow.json")
        frames = result["cad"]["pair"]["frames"]
    if np.any(frames.get("translation_m", (0, 0, 0))):
        raise ValueError("首页装配图只适用于本例零偏置姿态")
    for member in ("pinion", "wheel"):
        mesh = read(directory / result["cad"][member + "_mesh"])
        xyz = np.array(mesh["vertices_m"])
        if not spiral:
            # 防止用旧平端网格重新绘制 C01。旋转前在零件坐标系复核齿顶和齿根。
            gear = result["geometry"][member]
            radius = np.hypot(xyz[:, 0], xyz[:, 1])
            tolerance = result["cad"][member]["diagnostics"]["tolerance_m"]
            for end in ("inner_tip", "inner_root", "outer_tip", "outer_root"):
                r = gear[end + "_diameter_m"] / 2
                z = gear[end + "_axial_coordinate_m"]
                if np.min(np.hypot(radius - r, xyz[:, 2] - z)) > tolerance:
                    raise ValueError(f"{member} 的 {end} 与设计尺寸不符，请按 C01 重新生成直齿模型")
        xyz = xyz @ np.array(frames[member + "_rotation_rows"]).T
        if spiral:
            xyz = xyz[:, [2, 0, 1]] * [-1, 1, -1]
        # 大轮盘面朝上，小轮位于前方。坐标从 m 换成 mm。
        yield member, 1000 * xyz[:, [1, 2, 0]] * [1, -1, -1], np.array(mesh["triangles"])


def body(xyz, triangles, rgb):
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(triangles.astype(np.int64).ravel(), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputConnection(clean.GetOutputPort())
    normals.SetFeatureAngle(13.)
    normals.SplittingOn()
    normals.ConsistencyOn()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    mat = actor.GetProperty()
    mat.SetColor(*rgb)
    mat.SetInterpolationToPhong()
    mat.SetAmbient(.25)
    mat.SetDiffuse(.78)
    mat.SetSpecular(.40)
    mat.SetSpecularPower(30)
    # 用视图法向模拟条形灯反射，仅区分零件和齿面朝向，不代表材料或应力。
    actor.GetShaderProperty().AddFragmentShaderReplacement(
        "//VTK::Light::Impl", True, """//VTK::Light::Impl
        vec3 viewRay = normalize(vec3(vertexVCVSOutput.xy, vertexVCVSOutput.z * 0.26));
        vec3 r = reflect(viewRay, normalize(normalVCVSOutput));
        float sky = smoothstep(-0.45, 0.7, r.y);
        float strips = 0.64 * exp(-25.0 * pow(abs(r.x - 0.14),2.0)) + exp(-90.0 * pow(abs(r.y + 0.38*r.x - 0.4),2.0))
                     + 0.7*exp(-80.0 * pow(abs(r.x + 0.25*r.y - 0.8),2.0))
                     + exp(-65.0 * pow(abs(r.x + 0.1*r.y + 0.82),2.0));
        gl_FragData[0].rgb = (0.46 + 0.39 * sky + 0.24 * strips) * gl_FragData[0].rgb
                           + (0.24 * strips + 0.01 + 0.05*sky) * vec3(1,1,1);
        """, False)
    return actor


def render(directory, spiral, width=1900):
    """正投影，不叠加压力或位移颜色。每组装配独立按画面尺寸缩放。"""
    height = round(width * .64)
    scene = vtk.vtkRenderer()
    scene.SetBackground(1, 1, 1)
    vertices = []
    for member, xyz, cells in assembly(directory, spiral):
        color = (.86, .51, .24) if member == "pinion" else (.29, .51, .66)
        scene.AddActor(body(xyz, cells, color))
        vertices.append(xyz)

    points = np.vstack(vertices)
    eye = np.array([1.50, -1.26, 1.24])
    eye /= np.linalg.norm(eye)
    right = np.cross([0., 0., 1.], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    axes = np.array([right, up, eye])
    projected = points @ axes.T
    focus = .5 * (projected.max(0) + projected.min(0)) @ axes
    span = np.ptp(projected, axis=0)
    camera = scene.GetActiveCamera()
    camera.SetPosition(*(focus + 3 * max(span) * eye))
    camera.SetFocalPoint(*focus)
    camera.SetViewUp(*up)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(.52 * max(span[0] * height / width, span[1]))
    scene.ResetCameraClippingRange()
    lights = vtk.vtkLightKit()
    lights.SetKeyLightIntensity(.98)
    lights.SetKeyToFillRatio(3.5)
    lights.SetKeyToBackRatio(2.5)
    lights.AddLightsToRenderer(scene)
    scene.SetUseSSAO(True)
    scene.SetSSAORadius(max(span) * .08)
    scene.SetSSAOBias(max(span) * .0006)
    scene.SetSSAOKernelSize(128)
    scene.SetSSAOBlur(True)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.SetShowWindow(False)
    window.SetMultiSamples(0)
    window.SetSize(width, height)
    window.AddRenderer(scene)
    try:
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.ReadFrontBufferOff()
        grab.Update()
        pixels = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars())
        if not pixels.any() or pixels.min() == 255:
            raise RuntimeError("离屏渲染未生成有效的装配视图")
        return pixels.reshape(height, width, 3)[::-1].copy()
    finally:
        window.Finalize()
