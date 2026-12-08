"""以实际工作面的 CAD 拓扑和有限曲线确认 FE 工作面开边。"""
from __future__ import annotations

import math


def _cad_trim_edges(cad_faces):
    """统计各拓扑边在所选工作面中的使用次数，排除共用边和周期缝。"""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    from OCP.GeomAbs import (GeomAbs_BezierCurve, GeomAbs_BSplineCurve,
        GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Line)
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopoDS import TopoDS
    import numpy as np

    faces = TopTools_IndexedMapOfShape()
    edges = TopTools_IndexedMapOfShape()
    incidences = {}
    for face in cad_faces:
        if face.IsNull() or face.ShapeType() != TopAbs_FACE:
            raise ValueError('CAD 工作面必须是非空的实际拓扑面')
        if faces.FindIndex(face):
            raise ValueError('CAD 工作面不得重复指定同一拓扑面')
        faces.Add(face)
        face = TopoDS.Face_s(face)
        explorer = TopExp_Explorer(face, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS.Edge_s(explorer.Current())
            index = edges.Add(edge)
            incidences.setdefault(index, []).append(BRep_Tool.IsClosed_s(edge, face))
            explorer.Next()
    if faces.Extent() == 0:
        raise ValueError('必须提供物理齿的实际 CAD 工作面')

    supported = {GeomAbs_Line, GeomAbs_BezierCurve, GeomAbs_BSplineCurve,
        GeomAbs_Circle, GeomAbs_Ellipse}
    trims, excluded = [], []
    for index, uses in incidences.items():
        if len(uses) != 1 or uses[0]:
            continue
        edge = TopoDS.Edge_s(edges.FindKey(index))
        if BRep_Tool.Degenerated_s(edge):
            excluded.append({'cad_trim_edge_index': index, 'reason': 'CAD 裁边退化'})
            continue
        try:
            adapter = BRepAdaptor_Curve(edge)
            first, last = adapter.FirstParameter(), adapter.LastParameter()
            if not (math.isfinite(first) and math.isfinite(last) and first < last):
                excluded.append({'cad_trim_edge_index': index, 'reason': 'CAD 裁边参数域无效'})
                continue
            bbox = Bnd_Box()
            BRepBndLib.AddOptimal_s(edge, bbox, False, False)
            bounds = np.asarray(bbox.Get(), dtype=float).reshape((2, 3))
            curve = BRep_Tool.Curve_s(edge, first, last)
        except (RuntimeError, TypeError, ValueError):
            excluded.append({'cad_trim_edge_index': index, 'reason': '无法读取 CAD 裁边的有限三维曲线'})
            continue
        if curve is None or adapter.GetType() not in supported or not np.isfinite(bounds).all():
            excluded.append({'cad_trim_edge_index': index, 'reason': 'CAD 裁边曲线不支持有界弦误差核验'})
            continue
        trims.append((index, curve, first, last, bounds))
    return trims, excluded


def _project_to_trim(curve, first, last, point, tolerance):
    """返回有限裁边上的唯一端点参数，距离与容差在 CAD 内部使用 mm。"""
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from OCP.gp import gp_Pnt
    import numpy as np

    vertex = gp_Pnt(*point)
    try:
        projection = GeomAPI_ProjectPointOnCurve(vertex, curve, first, last)
        candidates = [(u, vertex.Distance(curve.Value(u))) for u in (first, last)]
        candidates.extend((projection.Parameter(i), projection.Distance(i))
            for i in range(1, projection.NbPoints()+1)
            if first <= projection.Parameter(i) <= last)
    except (RuntimeError, TypeError, ValueError):
        return None, 'CAD 有限曲线投影失败'
    parameter, distance = min(candidates, key=lambda row: row[1])
    if distance > tolerance:
        return None, '原 FE 节点超出 CAD 裁边端点公差'
    # 对近似等距、但曲线参数明显不同的投影保留未知，含周期接头歧义。
    parameter_roundoff = 128*np.finfo(float).eps*max(abs(first), abs(last), last-first)
    metric_roundoff = 128*np.finfo(float).eps*max(np.linalg.norm(point), tolerance)
    if any(abs(u-parameter) > parameter_roundoff and abs(error-distance) <= metric_roundoff
            for u, error in candidates):
        return None, '同一节点的 CAD 裁边投影参数不唯一'
    return (float(parameter), float(distance)), None


def _chord_bounds(curve, parameters, start, end, endpoint_errors):
    """返回双向距离的正权控制极点上界，全部为 mm。

    正权有理样条落在控制极点凸包内。到有限弦段的距离是凸函数，极点
    最大距离给出曲线到弦段的上界。曲线在弦轴上的投影是连续函数，
    覆盖其两个投影端点之间的轴向区间；两侧的弦尾用各自端点误差界定。
    """
    from OCP.Geom import Geom_TrimmedCurve
    from OCP.GeomConvert import GeomConvert
    import numpy as np

    lo, hi = sorted(parameters)
    if lo >= hi:
        return None, '两端未在同一有限 CAD 裁边上形成正参数区间'
    try:
        trimmed = Geom_TrimmedCurve(curve, lo, hi, True, False)
        spline = GeomConvert.CurveToBSplineCurve_s(trimmed)
        indices = range(1, spline.NbPoles()+1)
        weights = np.asarray([spline.Weight(i) for i in indices])
        poles = np.asarray([spline.Pole(i).Coord() for i in indices])
        projected_ends = np.asarray([curve.Value(u).Coord() for u in parameters])
    except (RuntimeError, TypeError, ValueError):
        return None, '有限 CAD 裁边区间不能转成精确样条'
    if (not len(poles) or not np.isfinite(poles).all() or not np.isfinite(weights).all()
            or np.any(weights <= 0.) or not np.isfinite(projected_ends).all()):
        return None, '裁边控制极点或权重无法给出凸包距离上界'
    chord = end-start
    length = float(np.linalg.norm(chord))
    axis = chord/length
    axial_ends = (projected_ends-start)@axis
    roundoff = 128*np.finfo(float).eps*max(np.linalg.norm(start), np.linalg.norm(end), length)
    if axial_ends[1]-axial_ends[0] <= roundoff:
        return None, '有限 CAD 裁边的两端无法按同一方向对应 FE 弦段'
    axial_poles = (poles-start)@axis
    ordered = axial_poles if parameters[1] > parameters[0] else axial_poles[::-1]
    if np.any(np.diff(ordered) < -roundoff):
        return None, 'CAD 区间控制多边形沿 FE 弦段回折，边界对应未决'
    if (axial_poles.min() < min(0., axial_ends[0])-roundoff or
            axial_poles.max() > max(length, axial_ends[1])+roundoff):
        return None, 'CAD 区间的控制极点越过已核验的弦端参数范围'
    closest = start+np.clip(axial_poles,0.,length)[:,None]*axis
    forward = float(np.linalg.norm(poles-closest, axis=1).max())+roundoff
    reverse = max(forward, *endpoint_errors)+roundoff
    return (forward, reverse), None


def _reject_overlapping_assignments(evidence):
    """同一 CAD 裁边的正参数区间应由 FE 开边各占一段，不能重复解释缺口。"""
    import numpy as np

    by_trim = {}
    for row in evidence:
        if row['status']=='verified':
            by_trim.setdefault(row['cad_trim_edge_index'],[]).append(row)
    for assigned in by_trim.values():
        ordered = sorted(assigned,key=lambda row:min(row['cad_parameter_interval']))
        farthest, max_hi = None, -math.inf
        for row in ordered:
            lo,hi = sorted(row['cad_parameter_interval'])
            tolerance = 128*np.finfo(float).eps*max(abs(lo),abs(hi),hi-lo)
            if lo < max_hi-tolerance:
                for overlap in (row,farthest):
                    overlap.update(status='unresolved',reason='多条 FE 开边重复占用同一 CAD 裁边的正参数区间')
            if hi > max_hi:
                farthest, max_hi = row,hi


def certify_native_flank_open_edges(compact, cad_faces, *, node_tolerance_m=8e-7,
        chord_tolerance_m=2e-6, progress=None):
    """将实际 FE 工作面开边绑定至同一物理齿的有限 CAD 裁边。

    compact遵循原生工作面格式，局部节点坐标用 m，CAD 曲线用 mm。
    两者均在该轮实体的材料坐标系内。返回原全局节点对与逐边证据，
    不改变输入，不装配刚度或求解。默认上界固定，超差和歧义均为未知。
    """
    import numpy as np

    for tolerance, name in ((node_tolerance_m, '端点'), (chord_tolerance_m, '弦段')):
        if isinstance(tolerance, bool) or not isinstance(tolerance, (float,int)) or not math.isfinite(tolerance) or tolerance <= 0.:
            raise ValueError(name+'公差须为正有限长度，单位 m')
    nodes = np.asarray(compact['nodes_m'], dtype=float)
    faces = np.asarray(compact['triangles'])
    ids = np.asarray(compact['global_node_ids'])
    total = compact['total_node_count']
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or not np.isfinite(nodes).all():
        raise ValueError('FE 节点须为有限三维坐标，单位 m')
    if (isinstance(total, bool) or not isinstance(total, int) or ids.shape != (len(nodes),) or
            ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= total or len(np.unique(ids)) != len(ids)):
        raise ValueError('FE 工作面须保留原整轮的唯一全局节点号')
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in 'iu'
            or faces.min() < 0 or faces.max() >= len(nodes)):
        raise ValueError('FE 工作面三角形节点布局无效')
    ordered_faces = np.sort(faces, axis=1)
    if np.any(np.diff(ordered_faces, axis=1)==0) or len(np.unique(ordered_faces, axis=0))!=len(faces):
        raise ValueError('FE 工作面有重复三角形或退化节点拓扑')
    edges = np.concatenate([faces[:, [a,b]] for a,b in ((0,1),(1,2),(2,0))])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(counts>2):
        raise ValueError('FE 工作面存在非流形边')
    open_edges = edges[counts==1]
    trims, excluded = _cad_trim_edges(cad_faces)
    node_tolerance = node_tolerance_m*1000.
    chord_tolerance = chord_tolerance_m*1000.
    xyz = nodes*1000.
    evidence = []
    cached_projections = {}
    for i, (a,b) in enumerate(open_edges):
        if ids[a]>ids[b]:a,b=b,a
        key = [int(ids[a]),int(ids[b])]
        start, end = xyz[[a,b]]
        if not np.linalg.norm(end-start)>0.:
            raise ValueError('FE 工作面开边长度退化')
        candidates, failures, chord_rejections = [], [], []
        for index, curve, first, last, bounds in trims:
            if (np.any(np.minimum(start,end) < bounds[0]-node_tolerance) or
                    np.any(np.maximum(start,end) > bounds[1]+node_tolerance)):
                continue
            projected = []
            for node in (a,b):
                cache_key = index, int(node)
                if cache_key not in cached_projections:
                    cached_projections[cache_key] = _project_to_trim(curve, first,last,xyz[node],node_tolerance)
                projected.append(cached_projections[cache_key])
            if any(item[0] is None for item in projected):
                failures.extend(item[1] for item in projected if item[1] is not None)
                continue
            parameters, distances = zip(*(item[0] for item in projected))
            bounds_3d, error = _chord_bounds(curve,parameters,start,end,distances)
            if error:
                failures.append(error)
                continue
            candidate = dict(cad_trim_edge_index=index, cad_parameter_interval=list(parameters),
                cad_endpoint_distances_m=[value*.001 for value in distances],
                cad_to_fe_distance_upper_bound_m=bounds_3d[0]*.001,
                fe_to_cad_distance_upper_bound_m=bounds_3d[1]*.001)
            if max(bounds_3d)>chord_tolerance:
                failures.append('双向弦段距离上界超出公差')
                chord_rejections.append(candidate)
                continue
            candidates.append(candidate)
        if len(candidates)==1:
            evidence.append(dict(global_node_ids=key,status='verified',reason='原 FE 开边与一条 CAD 有限裁边双向误差通过',**candidates[0]))
        else:
            reason = ('同一 FE 开边符合多条 CAD 裁边' if candidates else
                '没有同一条 CAD 裁边满足端点及整段双向误差要求')
            item=dict(global_node_ids=key,status='unresolved',reason=reason,
                matching_cad_trim_edge_indices=[row['cad_trim_edge_index'] for row in candidates],
                failed_checks=sorted(set(failures)))
            if chord_rejections:
                item['closest_rejected_chord']=min(chord_rejections,key=lambda row:row['fe_to_cad_distance_upper_bound_m'])
            evidence.append(item)
        if progress is not None and (i+1)%128==0:
            progress(dict(stage='native_cad_open_edge_matching',completed_edges=i+1,open_edges=len(open_edges)))
    _reject_overlapping_assignments(evidence)
    matched = [row['global_node_ids'] for row in evidence if row['status']=='verified']
    unresolved = [row['global_node_ids'] for row in evidence if row['status']=='unresolved']
    return dict(schema='bevel_native_CAD_FE_open_edge_evidence_v1',
        physical_boundary_edges=matched,unresolved_open_edges=unresolved,edge_evidence=evidence,
        cad_trim_edge_count=len(trims)+len(excluded),excluded_cad_trim_edges=excluded,
        fe_open_edge_count=len(open_edges),matched_open_edge_count=len(matched),unresolved_open_edge_count=len(unresolved),
        all_fe_open_edges_bound=bool(len(open_edges) and not unresolved),
        node_tolerance_m=float(node_tolerance_m),chord_tolerance_m=float(chord_tolerance_m),
        distance_bound_method='正权CAD样条控制极点到有限FE弦段的凸包上界及反向连续投影上界',
        stiffness_assembled=False,pressure_solved=False)
