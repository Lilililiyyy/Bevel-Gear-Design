"""真实 CAD 裁边匹配，包含内部缺片、共用缝和弦误差负控。"""
import math
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec('OCP') is not None and find_spec('numpy') is not None,
    '需要可选 CAD 与 NumPy 依赖')
class NativeBoundaryGeometryTests(unittest.TestCase):
    @staticmethod
    def _face(points):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
        from OCP.gp import gp_Pnt
        polygon = BRepBuilderAPI_MakePolygon()
        for point in points:
            polygon.Add(gp_Pnt(*point))
        polygon.Close()
        return BRepBuilderAPI_MakeFace(polygon.Wire()).Face()

    @staticmethod
    def _certify(nodes_mm, triangles, faces, **options):
        import numpy as np
        from bevel_gear.native_boundary_geometry import certify_native_flank_open_edges
        count = len(nodes_mm)
        compact = dict(nodes_m=np.asarray(nodes_mm)*.001, triangles=triangles,
            global_node_ids=[2*i+20 for i in range(count)], total_node_count=2*count+20)
        return certify_native_flank_open_edges(compact, faces, **options)

    def test_interior_missing_facet_preserves_only_the_known_outer_edges(self):
        nodes = [(x,y,0.) for y in range(4) for x in range(4)]
        triangles = []
        for j in range(3):
            for i in range(3):
                n = j*4+i
                triangles.extend(((n,n+1,n+5),(n,n+5,n+4)))
        face = self._face([(0,0,0),(3,0,0),(3,3,0),(0,3,0)])
        solid = self._certify(nodes, triangles, [face])
        self.assertEqual(solid['matched_open_edge_count'], 12)
        self.assertTrue(solid['all_fe_open_edges_bound'])
        triangles.remove((5,6,10))
        missing = self._certify(nodes, triangles, [face])
        self.assertEqual(missing['matched_open_edge_count'], 12)
        self.assertEqual({tuple(edge) for edge in missing['unresolved_open_edges']},
            {(30,32),(30,40),(32,40)})
        self.assertFalse(missing['all_fe_open_edges_bound'])

    def test_shared_cad_face_edge_cannot_certify_missing_fe_face(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        first = self._face([(0,0,0),(1,0,0),(1,1,0),(0,1,0)])
        second = self._face([(1,0,0),(2,0,0),(2,1,0),(1,1,0)])
        sewn = BRepBuilderAPI_Sewing(1e-8)
        sewn.Add(first)
        sewn.Add(second)
        sewn.Perform()
        explorer = TopExp_Explorer(sewn.SewedShape(), TopAbs_FACE)
        faces = []
        while explorer.More():
            faces.append(TopoDS.Face_s(explorer.Current()))
            explorer.Next()
        self.assertEqual(len(faces), 2)
        result = self._certify([(0,0,0),(1,0,0),(1,1,0),(0,1,0)], [(0,1,2),(0,2,3)], faces)
        self.assertEqual(result['cad_trim_edge_count'], 6)
        self.assertEqual(result['unresolved_open_edges'], [[22,24]])
        self.assertEqual(result['matched_open_edge_count'], 3)

    def test_arc_endpoints_alone_do_not_establish_the_chord_match(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
        from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
        radius, angle = 10., math.pi/4
        centre = (0.,0.,0.)
        first, last = (radius,0.,0.), (radius*math.cos(angle),radius*math.sin(angle),0.)
        arc = BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(gp_Pnt(*centre),gp_Dir(0.,0.,1.)),radius),0.,angle).Edge()
        wire = BRepBuilderAPI_MakeWire(arc,BRepBuilderAPI_MakeEdge(gp_Pnt(*last),gp_Pnt(*centre)).Edge(),
            BRepBuilderAPI_MakeEdge(gp_Pnt(*centre),gp_Pnt(*first)).Edge()).Wire()
        face = BRepBuilderAPI_MakeFace(wire).Face()
        nodes = [centre,first,last]
        strict = self._certify(nodes,[(0,1,2)],[face])
        self.assertEqual(strict['unresolved_open_edges'], [[22,24]])
        arc_evidence = strict['edge_evidence'][-1]
        self.assertEqual(arc_evidence['rejected_chord_candidate_count'],1)
        self.assertIn('双向弦段距离上界超出公差',arc_evidence['failed_checks'])
        rejected = arc_evidence['closest_rejected_chord']
        self.assertGreater(rejected['cad_to_fe_sampled_lower_bound_m'],2e-6)
        self.assertGreater(rejected['fe_to_cad_distance_upper_bound_m'],2e-6)
        self.assertEqual(rejected['cad_chord_bound_subinterval_count'],1)
        broad = self._certify(nodes,[(0,1,2)],[face],chord_tolerance_m=.002)
        self.assertEqual(broad['matched_open_edge_count'],3)
        exact_sagitta = .001*radius*(1.-math.cos(angle/2))
        self.assertGreaterEqual(broad['edge_evidence'][-1]['cad_to_fe_distance_upper_bound_m'],exact_sagitta)
        self.assertGreaterEqual(broad['edge_evidence'][-1]['fe_to_cad_distance_upper_bound_m'],exact_sagitta)

        # 公差介于真实弓高与单段凸包上界之间。圆弧在保持端点和整段
        # 投影条件的情况下可由分段凸包证明通过，不能以采样值代替上界。
        chord_tolerance = 1.05*exact_sagitta
        tightened = self._certify(nodes,[(0,1,2)],[face],chord_tolerance_m=chord_tolerance)
        self.assertEqual(tightened['matched_open_edge_count'],3)
        arc_evidence = tightened['edge_evidence'][-1]
        self.assertEqual(arc_evidence['cad_chord_bound_subinterval_count'],8)
        self.assertGreater(arc_evidence['initial_cad_to_fe_distance_upper_bound_m'],chord_tolerance)
        self.assertAlmostEqual(arc_evidence['cad_to_fe_sampled_lower_bound_m'],exact_sagitta,places=13)
        for name in ('cad_to_fe_distance_upper_bound_m','fe_to_cad_distance_upper_bound_m'):
            self.assertGreaterEqual(arc_evidence[name],exact_sagitta)
            self.assertLessEqual(arc_evidence[name],chord_tolerance)

        # 真实圆弧参数中点在圆弧上；审查记录边界保证候选唯一且未跨端点。
        from copy import deepcopy
        from bevel_gear.native_boundary_geometry import midpoint_native_cad_trim_m
        original = strict['edge_evidence'][-1]
        position = midpoint_native_cad_trim_m([face],original)
        self.assertAlmostEqual(position[0],.001*radius*math.cos(angle/2),places=14)
        self.assertAlmostEqual(position[1],.001*radius*math.sin(angle/2),places=14)
        self.assertAlmostEqual(position[2],0.,places=14)
        with self.assertRaisesRegex(ValueError,'唯一拒绝弦差候选'):
            midpoint_native_cad_trim_m([face],dict(original,rejected_chord_candidate_count=2))
        tampered = deepcopy(original)
        tampered['closest_rejected_chord']['cad_parameter_interval'] = [0.,2.*math.pi]
        with self.assertRaisesRegex(ValueError,'有限 CAD 裁边参数域'):
            midpoint_native_cad_trim_m([face],tampered)

    def test_two_open_edges_cannot_share_the_same_cad_interval(self):
        face = self._face([(0,0,0),(3,0,0),(3,3,0),(0,3,0)])
        nodes = [(0,0,0),(2,0,0),(0,1,0),(1,0,0),(3,0,0),(3,1,0)]
        evidence = self._certify(nodes, [(0,1,2),(3,4,5)],[face])
        self.assertIn([20,22],evidence['unresolved_open_edges'])
        self.assertIn([26,28],evidence['unresolved_open_edges'])
        rows = {tuple(row['global_node_ids']):row for row in evidence['edge_evidence']}
        self.assertIn('重复占用',rows[20,22]['reason'])
        self.assertIn('重复占用',rows[26,28]['reason'])


if __name__ == '__main__':
    unittest.main()
