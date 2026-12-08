"""实际双体TET4裁切接触，验证数值、几何证据及原算子重载。"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bevel_gear.distributed_fe_results import summarize_distributed_fe_cycle
from bevel_gear.distributed_pressure_domain import audit_distributed_response
from bevel_gear.native_fe_contact import solve_native_fe_contact
from bevel_gear.native_fe_operator import load_native_operator, safe, save_native_operator
from bevel_gear.native_pressure_domain import audit_native_partition_geometry
from examples.validate_native_contact import audit_dense_reference, build_fixture, run_validation


class NativePartialCellRealTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared, cls.template, cls.compact = build_fixture(partial_boundary=True)
        cls.answer = solve_native_fe_contact(cls.prepared, cls.template,
            compact_facets=cls.compact, allow_partial_cells=True, batch_cells=7,
            include_body_fields=True)

    def test_real_cut_cells_are_active_and_preserve_force_work_and_torque(self):
        self.assertTrue(self.answer['accepted'], self.answer['rejection_reasons'])
        result = self.answer['result']
        self.assertEqual(result['active_cell_keys'], [(0, 3, 4), (0, 4, 4)])
        self.assertTrue(self.answer['geometry_check']['passed'])
        self.assertGreaterEqual(self.answer['geometry_check']['loaded_FE_phi_geometry_check'][
            'minimum_remaining_gap_m'], -2e-7)
        dense = audit_dense_reference(self.prepared, self.answer, self.template)
        self.assertTrue(dense['passed'], dense)
        self.assertLess(abs(result['pinion_torque_relative_residual']), 1e-7)
        field = result['fields'][0]
        area = field['integration_area_plane_m2']
        active = field['contact_mask']
        np.testing.assert_allclose(area[active] / field['cell_area_m2'], .3875, rtol=1e-7)
        np.testing.assert_allclose(field['pressure_pa'] * area, field['forces_n'], rtol=1e-12, atol=1e-15)
        self.assertAlmostEqual(float(area[active].sum()), result['contact_area_plane_m2'], places=21)
        self.assertAlmostEqual(float(field['forces_n'].sum()), result['total_force_plane_n'], places=13)

    def test_actual_edge_certifies_only_adjacent_exterior_and_no_fake_corners(self):
        patch = self.answer['system']['geometry']['patches'][0]
        np.testing.assert_array_equal(patch['native_physical_exterior_mask'], patch['physical_exterior_mask'])
        self.assertTrue(patch['native_partial_cell_mask'][:, 4].all())
        self.assertFalse(patch['native_center_ray_valid_mask'][:, 4].any())
        self.assertFalse(patch['corner_valid_mask'][:, 4].any())
        self.assertTrue(np.isnan(patch['second_corner_points_world_m'][:, 4]).all())

        template = deepcopy(self.template)
        template['patches'][0]['physical_exterior_mask'][:, 2] = True
        checked = solve_native_fe_contact(self.prepared, template, compact_facets=self.compact,
            allow_partial_cells=True, batch_cells=7)
        exterior = checked['system']['geometry']['patches'][0]['native_physical_exterior_mask']
        self.assertTrue(exterior[:, 3].all())
        self.assertFalse(exterior[:, 2].any())

    def test_missing_interior_facet_is_rejected_before_qp(self):
        damaged = deepcopy(self.compact)
        wheel = damaged['wheel'][0]
        # 只从选取面移除内部三角。原有TET4实体及左缘声明均保留。
        removed = [i for i, facet in enumerate(wheel['triangles']) if set(facet) == {24, 25, 33}]
        self.assertEqual(len(removed), 1)
        wheel['triangles'] = np.delete(wheel['triangles'], removed, axis=0)
        answer = solve_native_fe_contact(self.prepared, self.template, compact_facets=damaged,
            allow_partial_cells=True, batch_cells=7)
        self.assertFalse(answer['accepted'])
        self.assertIsNone(answer['result'])
        self.assertFalse(answer['geometry_outer_history'])
        self.assertTrue(answer['system']['typed_patch_arrays'][0]['partial_records'])

    def test_archive_retains_original_effective_areas_pieces_and_load_columns(self):
        original = self.answer['system']
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / '边界部分面元算子'
            identity = save_native_operator(original, folder)
            restored = load_native_operator(folder)
            self.assertEqual(restored['operator_fingerprint'], identity['operator_fingerprint'])
            first = original['geometry']['patches'][0]
            second = restored['geometry']['patches'][0]
            for field in ('native_physical_exterior_mask','native_partial_cell_mask','native_effective_cell_area_m2'):
                np.testing.assert_array_equal(first[field], second[field])
            first = original['typed_patch_arrays'][0]
            second = restored['typed_patch_arrays'][0]
            for field in ('cell_to_column','piece_cell_indices','piece_vertices_xy_m','piece_integration_weights'):
                np.testing.assert_array_equal(first[field], second[field])
            for member, matrix in original['matrices'].items():
                self.assertEqual((matrix != restored['matrices'][member]).nnz, 0)
            bound_result = dict(self.answer['result'], **identity)
            meshes = {member: body.mesh for member, body in self.prepared.systems.items()}
            _, _, geometry_proof = audit_native_partition_geometry(restored, meshes, result=bound_result)
            self.assertTrue(geometry_proof['passed'])
            self.assertEqual(geometry_proof['accepted_partial_cell_count'], 8)
            self.assertEqual(geometry_proof['verified_physical_exterior_cell_count'], 8)
            response_proof = audit_distributed_response(self.prepared, restored, bound_result)
            self.assertTrue(response_proof['passed'])
            self.assertTrue(response_proof['effective_pressure_force_check']['passed'])
            # 压力字段独立篡改，即便原Wf、K和位移没变也须拒绝。
            altered_result = deepcopy(bound_result)
            altered_result['fields'][0]['pressure_pa'][3, 4] *= 1.01
            with self.assertRaises((ValueError, ArithmeticError)):
                audit_distributed_response(self.prepared, restored, altered_result)

    def test_cycle_response_uses_clipped_area_and_original_peak(self):
        result = self.answer['result']
        state = safe(dict(schema='bevel_distributed_fe_state_v1', phase_index=0,
            driving_angle_rad=self.template['driving_angle_rad'], accepted=self.answer['accepted'], result=result))
        response = summarize_distributed_fe_cycle([state])
        self.assertEqual(response['accepted_state_count'], 1)
        row = response['rows'][0]
        self.assertAlmostEqual(row['active_P0_area_plane_m2'], result['contact_area_plane_m2'], places=20)
        self.assertLess(row['active_P0_area_plane_m2'], 2 * result['fields'][0]['cell_area_m2'])
        self.assertEqual(row['maximum_pressure_pa'], result['maximum_pressure_pa'])
        self.assertAlmostEqual(row['total_force_plane_n'], result['total_force_plane_n'], places=14)
        self.assertEqual(row['total_te_rad'], result['total_loaded_te_rad'])
        self.assertEqual(row['wheel_axis_stiffness_nm_per_rad'], result['incremental_stiffness_nm_per_rad'])

    def test_public_validation_path(self):
        result = run_validation(partial_boundary=True)
        self.assertTrue(result['passed'], result['rejection_reasons'])
        self.assertEqual(len(result['partial_boundary']['loaded_partial_cells']), 2)
        self.assertEqual(result['partial_boundary']['verified_exterior_cells'], 8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
