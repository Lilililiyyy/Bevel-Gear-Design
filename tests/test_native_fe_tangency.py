"""有限转角无载首触与传动误差的解析回归。"""
import importlib.util
import math
import unittest


HAS_NUMERIC = all(importlib.util.find_spec(name) is not None for name in ('numpy', 'scipy', 'shapely'))


@unittest.skipUnless(HAS_NUMERIC, '需要可选 NumPy/SciPy/GEOS')
class NativeFETangencyTests(unittest.TestCase):
    def fixture(self, offsets_and_clearances, *, direction=1):
        import numpy as np
        from bevel_gear.native_fe_operator import compact_fe_boundary

        # 固定小轮工作面覆盖整个从动面投影；从动面绕过原点的 y 轴关闭间隙。
        nodes = dict(pinion=[], wheel=[])
        faces = dict(pinion={}, wheel={})
        patches = []
        frames = dict(
            pinion_rotation_rows=np.eye(3),
            wheel_rotation_rows=np.eye(3),
            pinion_axis_world=[0., 0., 1.],
            wheel_axis_world=[0., 1., 0.],
        )
        for index, (offset, clearance) in enumerate(offsets_and_clearances):
            y = .2*index
            pinion = [(0., y-.09, 0.), (.09, y, 0.), (0., y+.09, 0.), (-.09, y, 0.)]
            wheel = [(direction*.02, y-.01, clearance), (direction*.04, y, clearance),
                     (direction*.02, y+.01, clearance)]
            wheel_faces = [(0, 2, 1)] if direction > 0 else [(0, 1, 2)]
            for member, vertices, triangles in (
                ('pinion', pinion, [(0, 1, 2), (0, 2, 3)]), ('wheel', wheel, wheel_faces),
            ):
                faces[member][offset] = np.asarray(triangles)+len(nodes[member])
                nodes[member].extend(vertices)
            patches.append(dict(
                tooth_offset=offset, plane_origin_world_m=[0., y, 0.],
                plane_tangent_rows=[[1., 0., 0.], [0., 1., 0.]],
                plane_outward_normal_world=[0., 0., 1.],
            ))
        compact = {
            member: {offset: compact_fe_boundary(dict(nodes_m=nodes[member]), member,
                                                  boundary_triangles=triangles)
                     for offset, triangles in member_faces.items()}
            for member, member_faces in faces.items()
        }
        return compact, patches, frames

    def test_first_tooth_and_te_use_finite_angle_in_both_torque_directions(self):
        from bevel_gear.native_fe_tangency import solve_native_fe_tangency

        for direction in (1, -1):
            with self.subTest(direction=direction):
                # 先列出后触齿，防止实现把第一个齿或各齿平均值当作首触。
                clearance = 16e-6
                fixture = self.fixture([(0, 30e-6), (-1, clearance)], direction=direction)
                driver = .14
                ratio = .4
                reference = -.057
                loaded = reference + direction*.0009
                result = solve_native_fe_tangency(
                    *fixture, reference_follower_angle_rad=reference, driving_angle_rad=driver,
                    pinion_to_wheel_ratio=ratio, loaded_follower_angle_rad=loaded,
                    pinion_torque_nm=direction*64., gap_tolerance_m=1e-11,
                )

                # 最远点的 z 坐标为 h cos(delta) - direction*x_max sin(delta)。
                expected = reference + direction*math.atan(clearance/.04)
                self.assertEqual(result['contact']['tooth_offset'], -1)
                self.assertGreaterEqual(result['minimum_gap_m'], 0.)
                self.assertLessEqual(result['minimum_gap_m'], 1e-11)
                self.assertAlmostEqual(result['unloaded_follower_angle_rad'], expected, delta=3e-10)
                self.assertAlmostEqual(result['unloaded_te_rad'], expected+ratio*driver, delta=3e-10)
                self.assertAlmostEqual(result['elastic_te_rad'], loaded-expected, delta=3e-10)
                self.assertAlmostEqual(result['total_loaded_te_rad'], loaded+ratio*driver, delta=1e-14)
                self.assertAlmostEqual(result['unloaded_te_rad']+result['elastic_te_rad'],
                                       result['total_loaded_te_rad'], delta=1e-14)

    def test_reference_on_penetrating_side_is_not_treated_as_unloaded(self):
        from bevel_gear.native_fe_tangency import solve_native_fe_tangency

        clearance = 16e-6
        compact, patches, frames = self.fixture([(2, clearance)])
        initial_rotation = .00065
        sine, cosine = math.sin(initial_rotation), math.cos(initial_rotation)
        frames['wheel_rotation_rows'] = [[cosine, 0., sine], [0., 1., 0.], [-sine, 0., cosine]]
        result = solve_native_fe_tangency(
            compact, patches, frames, reference_follower_angle_rad=.012, driving_angle_rad=0.,
            pinion_to_wheel_ratio=.5, loaded_follower_angle_rad=.0121,
            pinion_torque_nm=64., gap_tolerance_m=1e-11,
        )
        expected = .012+math.atan(clearance/.04)-initial_rotation
        self.assertAlmostEqual(result['unloaded_follower_angle_rad'], expected, delta=3e-10)
        self.assertGreater(result['elastic_te_rad'], .0001)

    def test_first_contact_can_be_between_original_mesh_vertices(self):
        from bevel_gear.native_fe_operator import compact_fe_boundary
        from bevel_gear.native_fe_tangency import solve_native_fe_tangency

        clearance = 16e-6
        compact, patches, frames = self.fixture([(0, clearance)])
        pinion = [(0., -.04, 0.), (.06, -.04, 0.), (0., .02, 0.)]
        wheel = [(0., -.02, clearance), (0., .04, clearance), (.06, .04, clearance)]
        for member, nodes in (('pinion', pinion), ('wheel', wheel)):
            compact[member][0] = compact_fe_boundary(
                dict(nodes_m=nodes, boundary_triangles=[(0, 1, 2)]), member,
            )
        result = solve_native_fe_tangency(
            compact, patches, frames, reference_follower_angle_rad=0., driving_angle_rad=0.,
            pinion_to_wheel_ratio=.5, loaded_follower_angle_rad=.001,
            pinion_torque_nm=64., gap_tolerance_m=1e-11,
        )
        # 投影斜边相交时 x_w + x_world = .04 m，且轮面高度恰为零。
        # 则 x_w = h cot(delta)，x_world = h / sin(delta)，交点不是任何原节点。
        expected = 2*math.atan(clearance/.04)
        self.assertAlmostEqual(result['unloaded_follower_angle_rad'], expected, delta=6e-10)

    def test_rejects_open_interval_without_a_tangency(self):
        from bevel_gear.native_fe_tangency import solve_native_fe_tangency

        fixture = self.fixture([(0, 30e-6)])
        with self.assertRaises(ArithmeticError):
            solve_native_fe_tangency(
                *fixture, reference_follower_angle_rad=0., driving_angle_rad=0.,
                pinion_to_wheel_ratio=.5, loaded_follower_angle_rad=.0001,
                pinion_torque_nm=64., maximum_rotation_rad=.0002,
            )


if __name__ == '__main__':
    unittest.main()
