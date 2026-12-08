"""用真实 CAD 与小型四面体工作面检验边界识别和压力格预检。"""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


HAS_DEPENDENCIES = all(
    importlib.util.find_spec(name) is not None for name in ('OCP', 'numpy', 'scipy', 'shapely')
)


def build_boundary_preflight_fixture():
    """保存同尺寸 CAD 和实际 TET4 外表面，整个构造不生成刚度矩阵。"""
    import numpy as np
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from bevel_gear.native_case_geometry import evaluate_grid
    from examples.validate_native_contact import _block

    divisions = 7
    width_m = depth_m = .001
    pinion_centre_m = .030
    wheel_edge_m = pinion_centre_m + .000070
    wheel_centre_m = wheel_edge_m + width_m / 2

    # CAD 几何内核使用 mm。下块上表面与上块下表面均为实际 BRep 实体面。
    pinion = BRepPrimAPI_MakeBox(
        gp_Pnt(1000 * (pinion_centre_m - width_m / 2), -.5, -1.), 1., 1., 1.)
    wheel = BRepPrimAPI_MakeBox(gp_Pnt(1000 * wheel_edge_m, -.5, 0.), 1., 1., 1.)
    cad_faces = {'pinion': [pinion.TopFace()], 'wheel': [wheel.BottomFace()]}

    meshes = {}
    compact = {}
    centres_m = {'pinion': pinion_centre_m, 'wheel': wheel_centre_m}
    for member, centre_m in centres_m.items():
        mesh, _, working_facets = _block(
            member, divisions=divisions, width_m=width_m, depth_m=depth_m,
            centre_x_m=centre_m, radius_m=float('inf'))
        meshes[member] = mesh
        compact[member] = {0: working_facets}
    assert sum(len(mesh.nodes_m) for mesh in meshes.values()) == 384

    # 用实际裁切面求测试射线。生产模板调用同一格心/四角分类器。
    intersectors = {}
    for member, faces in cad_faces.items():
        engine = IntCurvesFace_ShapeIntersector()
        engine.Load(faces[0], 1e-7)
        intersectors[member] = engine

    def cad_query(tooth_offset, points_xy_m):
        if tooth_offset != 0:
            raise AssertionError('本试件仅包括一个物理齿面')
        states = []
        for x_m, y_m in points_xy_m:
            ray = gp_Lin(gp_Pnt(1000 * (pinion_centre_m + x_m), 1000 * y_m, 0.), gp_Dir(0., 0., 1.))
            state = 'valid'
            for member, engine in intersectors.items():
                engine.Perform(ray, -2., 2.)
                if not engine.IsDone() or engine.NbPnt() > 1:
                    state = 'unresolved'
                    break
                if engine.NbPnt() == 0:
                    state = member + ':OCP_proven_outside_trimmed_face'
                    break
            states.append(state)
        states = np.asarray(states)
        return dict(valid=states == 'valid', torque=states == 'valid', status=states, unresolved=states == 'unresolved')

    grid = dict(x_count=8, y_count=8, spacing_x_m=.0008/7, spacing_y_m=.0008/7, origin_xy_m=[-.0004, -.0004])
    complete_request, cad_evidence = evaluate_grid(cad_query, 0, grid, include_boundary_candidates=True)
    extension = np.asarray(cad_evidence['boundary_extension_candidate_mask'], dtype=bool)
    frames = dict(
        pinion_rotation_rows=np.eye(3).tolist(), wheel_rotation_rows=np.eye(3).tolist(),
        pinion_axis_world=[0., 1., 0.], wheel_axis_world=[0., -1., 0.], translation_m=[0., 0., 0.])
    geometry_template = dict(
        frames=frames, driving_angle_rad=0., reference_follower_angle_rad=0.,
        pinion_torque_nm=-.003, pinion_to_wheel_ratio=1.,
        patches=[dict(
            tooth_offset=0, requested_mask=complete_request,
            source_material_reference_frames=deepcopy(frames),
            grid=grid,
            plane=dict(origin_world_m=[pinion_centre_m, 0., 0.],
                tangent_rows=[[1., 0., 0.], [0., 1., 0.]], normal_world=[0., 0., 1.]))])
    return meshes, compact, cad_faces, geometry_template, {0: extension}, cad_evidence


@unittest.skipUnless(HAS_DEPENDENCIES, '需要 NumPy、SciPy、Shapely 与实际 OCP CAD')
class NativeBoundaryPreflightRealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meshes, cls.compact, cls.faces, cls.template, cls.extension, cls.cad_evidence = (
            build_boundary_preflight_fixture())

    def _cad_edge_evidence(self, compact):
        from bevel_gear.native_boundary_geometry import certify_native_flank_open_edges

        return {
            member: certify_native_flank_open_edges(compact[member][0], faces)
            for member, faces in self.faces.items()
        }

    def _preflight(self, compact):
        from bevel_gear.native_boundary_preflight import preflight_native_boundary_grid

        evidence = self._cad_edge_evidence(compact)
        edges = {0: {member: report['physical_boundary_edges'] for member, report in evidence.items()}}
        with patch('bevel_gear.elasticity.ElasticSystem',
                side_effect=AssertionError('几何预检不应组装刚度矩阵')):
            outcome = preflight_native_boundary_grid(
                compact, self.template, edges, extension_masks_by_offset=self.extension, batch_cells=7)
        return outcome, evidence

    def _with_removed_working_facet(self):
        import numpy as np

        damaged = deepcopy(self.compact)
        wheel = damaged['wheel'][0]
        # 只移除所选工作面的一片真实 TET4 外表面，保持实体网格和 CAD 不变。
        missing = [i for i, face in enumerate(wheel['triangles']) if set(face) == {24, 25, 33}]
        self.assertEqual(len(missing), 1)
        wheel['triangles'] = np.delete(wheel['triangles'], missing, axis=0)
        return damaged

    def test_real_cad_edge_promotes_clipped_cells_only(self):
        import numpy as np

        result, evidence = self._preflight(self.compact)
        # 大轮工作面的实际左边由七段原全局节点边组成。
        expected = {tuple(sorted((8 * i, 8 * (i + 1)))) for i in range(7)}
        self.assertTrue(expected.issubset(map(tuple, evidence['wheel']['physical_boundary_edges'])))
        self.assertFalse(evidence['wheel']['unresolved_open_edges'])
        self.assertTrue(result['ready_for_solver'])
        cells = result['patches'][0]
        self.assertTrue(np.asarray(cells['complete_mask'])[:, 5:].all())
        np.testing.assert_array_equal(cells['verified_partial_mask'], self.extension[0])
        self.assertTrue(np.asarray(cells['physical_exterior_mask'])[:, 3].all())
        self.assertTrue(np.asarray(cells['unexamined_mask'])[:, :3].all())
        self.assertFalse(np.asarray(cells['required_unknown_mask']).any())
        original = self.template['patches'][0]['requested_mask']
        self.assertTrue(original[:, 5:].all())
        self.assertTrue(self.extension[0][:, 4].all())
        self.assertEqual(int(self.extension[0].sum()), 8)
        solver_patch = result['solver_template']['patches'][0]
        np.testing.assert_array_equal(solver_patch['requested_mask'], original | self.extension[0])
        np.testing.assert_array_equal(solver_patch['partial_boundary_mask'], self.extension[0])
        self.assertFalse(original[:, :5].any())

    def test_removed_actual_facet_near_cad_edge_remains_unknown(self):
        damaged = self._with_removed_working_facet()
        result, evidence = self._preflight(damaged)
        self.assertTrue(evidence['wheel']['unresolved_open_edges'])
        self.assertFalse(result['ready_for_solver'])
        self.assertIsNone(result['solver_template'])
        cells = result['patches'][0]
        self.assertTrue(cells['required_unknown_mask'][3][4])
        self.assertFalse(cells['verified_partial_mask'][3][4])
        self.assertFalse(cells['physical_exterior_mask'][3][3])
        self.assertTrue(cells['verified_partial_mask'][1][4])

    def test_case_entry_preserves_evidence_and_exports_only_bound_templates(self):
        from bevel_gear.native_case_geometry import file_sha256, read_json
        from examples.run_native_fe_case import _preflight_case_entries, _write

        # 固化实际 CAD 试件的预检输入，再通过正式案例入口检查证据和输出。
        binding = {'test_workpiece': '双体实际 CAD 与 TET4 工作面'}
        with tempfile.TemporaryDirectory() as temporary:
            for scenario in ('完整', '工作面缺片', 'CAD探针未决'):
                with self.subTest(scenario=scenario):
                    output = Path(temporary) / scenario
                    rel = 'fixture/phase_0000.json'
                    source = output / 'templates' / rel
                    evidence = source.with_name(source.stem + '.geometry_checks.json')
                    _write(source, {'template': self.template})
                    cad_report = dict(deepcopy(self.cad_evidence), tooth_offset=0)
                    if scenario == 'CAD探针未决':
                        cad_report['completed'] = False
                        cad_report['centers']['unresolved_count'] = 1
                        cad_report['centers']['unresolved'] = [
                            dict(row=0, column=0, reason='OCP_finite_face_intersection_unresolved')]
                    _write(evidence, {'patches': [cad_report]})
                    source_hash = file_sha256(source)
                    entry = dict(name='fixture', phase_index=0, driving_angle_rad=0., file=rel, sha256=source_hash)
                    compact = self._with_removed_working_facet() if scenario == '工作面缺片' else self.compact
                    entries = _preflight_case_entries({'entries': [entry]}, output, compact,
                        boundary_proof={0: self._cad_edge_evidence(compact)}, cad_and_mesh_binding=binding)
                    summary = read_json(output / 'boundary_preflight_summary.json')
                    self.assertEqual(summary['model_mesh_binding'], binding)
                    self.assertIs(summary['ready_for_solver'], scenario == '完整')
                    self.assertIs(summary['K_assembled'], False)
                    self.assertIs(summary['pressure_solved'], False)
                    boundary_hash = file_sha256(output / 'physical_boundary_edges.json')
                    self.assertEqual(summary['physical_boundary_edges_sha256'], boundary_hash)
                    report_file = output / summary['checks'][0]['file']
                    self.assertEqual(summary['checks'][0]['sha256'], file_sha256(report_file))
                    report = read_json(report_file)
                    self.assertEqual(report['physical_boundary_edges_sha256'], boundary_hash)
                    self.assertEqual(report['cad_template_sha256'], source_hash)
                    self.assertEqual(report['cad_probe_report_sha256'], file_sha256(evidence))
                    self.assertEqual(file_sha256(source), source_hash)
                    solver_file = output / 'boundary_templates' / rel
                    if scenario != '完整':
                        self.assertFalse(entries)
                        self.assertFalse(solver_file.exists())
                        self.assertNotIn('solver_template_sha256', report)
                        if scenario == 'CAD探针未决':
                            self.assertEqual(report['unresolved_CAD_probe_offsets'], [0])
                    else:
                        self.assertEqual(len(entries), 1)
                        self.assertEqual(entries[0]['sha256'], file_sha256(solver_file))
                        self.assertEqual(report['solver_template_sha256'], file_sha256(solver_file))
                        actual = read_json(solver_file)['template']['patches'][0]
                        self.assertTrue(all(row[4] for row in actual['partial_boundary_mask']))
                        self.assertTrue(all(row[3] for row in actual['physical_exterior_mask']))

    def test_only_mixed_admissible_and_outside_probes_admit_a_candidate(self):
        import numpy as np
        from bevel_gear.native_case_geometry import evaluate_grid

        grid = self.template['patches'][0]['grid']

        def classify_with_rejection(case):
            def query(_, points):
                # 同一连续裁边，在有效侧引入不同的探针分类，仅作分类负控。
                valid = points[:, 0] >= .000070
                torque = valid.copy()
                unresolved = np.zeros(len(points), dtype=bool)
                marked = np.isclose(points[:, 0], .0008/7, rtol=0., atol=1e-13)
                if case == 'unknown':
                    valid[marked] = False
                    unresolved[marked] = True
                    torque[marked] = False
                elif case == 'opposing_torque':
                    torque[marked] = False
                else:
                    valid[:] = False
                    torque[:] = False
                status = np.where(unresolved, 'OCP_finite_face_intersection_unresolved',
                    np.where(valid, 'valid', 'OCP_proven_outside_trimmed_face'))
                return dict(valid=valid, torque=torque, status=status, unresolved=unresolved)
            return evaluate_grid(query, 0, grid, include_boundary_candidates=True)

        for case in ('unknown', 'opposing_torque', 'all_outside'):
            with self.subTest(case=case):
                requested, evidence = classify_with_rejection(case)
                self.assertFalse(np.asarray(evidence['boundary_extension_candidate_mask'])[:, 4].any())
                outside = np.asarray(evidence['cad_exterior_probe_mask'])
                if case == 'all_outside':
                    self.assertTrue(outside.all())
                    self.assertFalse(requested.any())
                    self.assertFalse(np.asarray(evidence['boundary_extension_candidate_mask']).any())
                else:
                    self.assertFalse(outside[:, 4].any())
                self.assertIs(evidence['completed'], case != 'unknown')


if __name__ == '__main__':
    unittest.main()
