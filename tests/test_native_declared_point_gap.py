"""点间隙声明绑定的纯协议控制；不构建FE系统，不冒充新数值结果。"""
from copy import deepcopy
import unittest

from bevel_gear.native_results_geometry import validate_original_native_geometry_gate


class DeclaredPointGapTests(unittest.TestCase):
    @staticmethod
    def geometry_result(tolerance,point_penetration):
        initial=dict(passed=True,partial_cells=0,checked_vertices=3,minimum_remaining_gap_m=-point_penetration,
            maximum_mean_vs_QP_error_m=0.,maximum_original_q_mean_vs_W_mean_error_m=0.)
        loaded=dict(passed=True,partial_cells=0,checked_vertices=3,minimum_remaining_gap_m=-point_penetration,
            finite_phi_geometry_rebuilt=True,maximum_cell_mean_error_m=0.)
        row=dict(tooth_offset=0,row=0,column=0,loaded_complete=True,old_minimum_piece_vertex_gap_m=-point_penetration,
            loaded_minimum_piece_vertex_gap_m=-point_penetration,old_mean_remaining_m=0.,reference_remaining_gap_m=0.,loaded_vs_old_predicted_mean_error_m=0.)
        return dict(geometry_check=dict(completed=True,passed=True,source_NURBS_gap_reused=False,
            tolerances=dict(mean_error_m=1e-10,penetration_m=tolerance),initial_piece_vertex_check=initial,loaded_FE_phi_geometry_check=loaded,cell_checks=[row],delta_theta_rad=0.),
            fields=[dict(tooth_offset=0,valid_mask=[[True]])],linearization_step_theta_rad=0.,equilibrium=dict(theta_rad=0.),
            reference_follower_angle_rad=0.,loaded_follower_angle_rad=0.,geometry=dict(pinion_to_wheel_ratio=17/47,driving_angle_rad=0.),total_loaded_te_rad=0.)

    def test_bound_default_explicit_range_and_original_mean_failed_gate(self):
        old=self.geometry_result(2e-7,.1e-6);old_before=deepcopy(old)
        self.assertEqual(validate_original_native_geometry_gate(old)['penetration_tolerance_m'],2e-7)
        self.assertEqual(old,old_before)
        engineering=self.geometry_result(1e-6,.323e-6);before=deepcopy(engineering)
        value=validate_original_native_geometry_gate(engineering,declared_controls=dict(maximum_piece_penetration_m=1e-6))
        self.assertEqual(value['penetration_tolerance_m'],1e-6);self.assertEqual(engineering,before)
        # reported值不代替输入声明；未声明、错声明和超过API新上限均拒绝。
        for controls in (None,{},dict(maximum_piece_penetration_m=.8e-6),dict(maximum_piece_penetration_m=1.01e-6)):
            with self.subTest(controls=controls),self.assertRaises(ValueError):
                validate_original_native_geometry_gate(engineering,declared_controls=controls)
        wrong_mean=deepcopy(engineering);wrong_mean['geometry_check']['tolerances']['mean_error_m']=2e-10
        with self.assertRaises(ValueError):validate_original_native_geometry_gate(wrong_mean,declared_controls=dict(maximum_piece_penetration_m=1e-6))
        failed=deepcopy(engineering);failed['geometry_check']['passed']=False;unchanged=deepcopy(failed)
        with self.assertRaises(ValueError):validate_original_native_geometry_gate(failed,declared_controls=dict(maximum_piece_penetration_m=1e-6))
        self.assertEqual(failed,unchanged)

    @classmethod
    def partial_result(cls):
        result=cls.geometry_result(2e-7,.1e-6)
        source=[[True,True,True,False]]
        result['fields'][0]['valid_mask']=deepcopy(source)
        result['geometry'].update(allow_partial_cells=True,patches=[
            dict(tooth_offset=0,source_valid_mask=source,valid_mask=deepcopy(source),
                native_partial_cell_mask=[[True,False,False,False]],partial_boundary_mask=[[True,True,False,False]])])
        proof=result['geometry_check']
        proof['initial_piece_vertex_check']['partial_cells']=1
        proof['loaded_FE_phi_geometry_check'].update(partial_cells=1,lost_verified_physical_exterior_cells=0)
        rows=proof['cell_checks'];complete=rows[0]
        rows.extend((dict(complete,column=1,loaded_complete=False,loaded_verified_partial=True),dict(complete,column=2)))
        proof['patch_checks']=[dict(tooth_offset=0,original_native_cells=3,loaded_complete_cells=2,loaded_partial_cells=1)]
        return result

    def test_bound_partials_can_change_category_under_finite_rotation(self):
        result=self.partial_result();unchanged=deepcopy(result)
        proof=validate_original_native_geometry_gate(result,declared_controls=dict(allow_partial_cells=True))
        self.assertEqual(proof['checked_cells'],3)
        self.assertEqual(proof['initial_verified_partial_cells'],1)
        self.assertEqual(proof['loaded_verified_partial_cells'],1)
        self.assertEqual(proof['lost_verified_physical_exterior_cells'],0)
        self.assertFalse(proof['independent_finite_phi_recheck_performed'])
        self.assertEqual(result,unchanged)

    def test_rejects_unbound_or_contradictory_partial_coverage(self):
        result=self.partial_result()
        with self.assertRaisesRegex(ValueError,'已绑定声明'):
            validate_original_native_geometry_gate(result)
        for path,value,reason in (
                (('geometry','allow_partial_cells'),False,'已绑定声明'),
                (('geometry','patches',0,'partial_boundary_mask'),[[False,True,False,False]],'边界声明'),
                (('geometry','patches',0,'partial_boundary_mask'),[[True,True,False,True]],'边界声明'),
                (('geometry','patches',0,'partial_boundary_mask'),[[True,False,False,False]],'逐格门控'),
                (('geometry','patches',0,'valid_mask'),[[True,True,False,False]],'原请求'),
                (('geometry_check','cell_checks',1,'loaded_complete'),True,'逐格门控'),
                (('geometry_check','cell_checks',1,'loaded_verified_partial'),False,'逐格门控'),
                (('geometry_check','initial_piece_vertex_check','partial_cells'),0,'裁切格计数'),
                (('geometry_check','loaded_FE_phi_geometry_check','partial_cells'),0,'裁切格计数'),
                (('geometry_check','loaded_FE_phi_geometry_check','lost_verified_physical_exterior_cells'),1,'物理外域'),
                (('geometry_check','patch_checks',0,'loaded_partial_cells'),0,'逐齿覆盖计数'),
                (('geometry_check','cell_checks',1,'loaded_minimum_piece_vertex_gap_m'),-3e-7,'逐格门控'),
                (('geometry_check','loaded_FE_phi_geometry_check','maximum_cell_mean_error_m'),2e-10,'平均间隙')):
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,reason):
                invalid=deepcopy(result);parent=invalid
                for key in path[:-1]:parent=parent[key]
                parent[path[-1]]=value
                validate_original_native_geometry_gate(invalid,declared_controls=dict(allow_partial_cells=True))


if __name__=='__main__':unittest.main()
