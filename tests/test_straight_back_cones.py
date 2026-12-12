"""新写回归测试，直接检查直齿实体的端部、孔壁和相切装配。"""
from importlib.util import find_spec
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bevel_gear.cad_import import ImportedCadModel, export_model_step, load_step_model
from bevel_gear.gear_pair import StraightBevelPair
from bevel_gear.straight_cad import (StraightCadSettings, build_straight_tooth_sector,
                                     sample_straight_contact_points)
from bevel_gear.workflow import _assembly, _selected_tca, load_bevel_case


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


@unittest.skipUnless(all(find_spec(name) for name in ("OCP", "numpy", "scipy")), "需要 CAD 和数值计算依赖")
class StraightBackConeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = load_bevel_case(ROOT / "examples" / "straight_16_32_case.json")
        cls.pair = StraightBevelPair(cls.case)
        cls.models = cls.pair.build_models(
            cls.case["cad"]["pinion"], cls.case["cad"]["wheel"])
        cls.reloaded = {}
        with TemporaryDirectory() as directory:
            for member, model in cls.models.items():
                path = Path(directory) / (member + ".step")
                export_model_step(ImportedCadModel(model.shape, model.diagnostics), path)
                cls.reloaded[member] = load_step_model(path)

    def test_solid_dimensions(self):
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_VERTEX
        from OCP.TopExp import TopExp
        from OCP.TopTools import TopTools_IndexedMapOfShape
        from OCP.TopoDS import TopoDS

        for member, model in self.models.items():
            with self.subTest(member=member):
                gear = getattr(self.pair.geometry(), member)
                step = self.reloaded[member]
                self.assertTrue(step.diagnostics["closed_solid"])
                self.assertEqual(step.diagnostics["solids"], 1)
                self.assertGreater(step.diagnostics["volume_m3"], 0)
                faces = [i for group in model.face_groups.values() for i in group]
                self.assertEqual(sorted(faces), list(range(model.diagnostics["faces"])))
                # 从实际拓扑点取径向、轴向坐标，内核 mm 换成 m。不能只查建模输入。
                vertices = TopTools_IndexedMapOfShape()
                TopExp.MapShapes_s(step.shape, TopAbs_VERTEX, vertices)
                rz = []
                for i in range(1, vertices.Extent() + 1):
                    point = BRep_Tool.Pnt_s(TopoDS.Vertex_s(vertices.FindKey(i)))
                    rz.append((math.hypot(point.X(), point.Y()) / 1000, point.Z() / 1000))
                tol = model.settings.tolerance_m
                self.assertAlmostEqual(max(r for r, z in rz), gear.outer_tip_diameter_m / 2, delta=tol)
                self.assertAlmostEqual(min(r for r, z in rz), model.settings.bore_diameter_m / 2, delta=tol)
                for end in ("inner_tip", "inner_root", "outer_tip", "outer_root"):
                    r0 = getattr(gear, end + "_diameter_m") / 2
                    z0 = getattr(gear, end + "_axial_coordinate_m")
                    matches = sum(math.hypot(r - r0, z - z0) < tol for r, z in rz)
                    self.assertGreaterEqual(matches, 2 * gear.teeth, end)

    def test_contact_limits(self):
        for model in self.models.values():
            grid = sample_straight_contact_points(model, width_count=2, edge_margin=0)
            surface = model.surface
            delta = surface.profile.pitch_cone_angle_rad
            for (x, y, z), (u, v) in zip(grid["points_m"], grid["uv"]):
                s = math.hypot(x, y) * math.sin(delta) + z * math.cos(delta)
                target = surface.inner_cone_distance_m if u == 0 else surface.outer_cone_distance_m
                self.assertAlmostEqual(s, target, places=12)
        # 离开零位后球半径与节锥距不同，接触线必须同时落在两轮齿宽内。
        angle = math.radians(-5.625)
        result = self.pair.tca(angle, tooth_offset=1, cad_models=self.models)
        self.assertTrue(result["converged"])
        line = result["contact_line"]
        starts, stops = [], []
        for member, model in self.models.items():
            surface = model.surface
            scale = math.cos(result[member + "_polar_angle_rad"] - surface.profile.pitch_cone_angle_rad)
            starts.append(surface.inner_cone_distance_m / scale)
            stops.append(surface.outer_cone_distance_m / scale)
        self.assertAlmostEqual(line[0]["cone_distance_m"], max(starts), places=12)
        self.assertAlmostEqual(line[-1]["cone_distance_m"], min(stops), places=12)
        outside = self.pair.tca(angle, tooth_offset=1, cad_models=self.models, cone_distance_bounds_m=(.08, .09))
        self.assertEqual(outside["status"], "outside_finite_tooth")
        with self.assertRaises(ValueError):
            self.pair.tca(0., cad_models={"pinion": self.models["wheel"], "wheel": self.models["pinion"]})

    def test_step_assembly_at_all_case_angles(self):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp, TopExp_Explorer
        from OCP.TopTools import TopTools_IndexedMapOfShape

        # 逐一复查九个相切姿态，包括对基锥附近插值振荡敏感的 +2.8125° 和 +8.4375°。
        analysis = self.case["analysis"]
        self.assertEqual(len(analysis["driver_angles_rad"]), 9)
        for angle in analysis["driver_angles_rad"]:
            with self.subTest(angle_rad=angle):
                candidates = [self.pair.tca(angle, tooth_offset=k, cad_models=self.models)
                              for k in analysis["tooth_offsets"]]
                tca = _selected_tca(candidates, self.case["load"]["ltca_torque_sign"])
                self.assertIsNotNone(tca)
                assembly = _assembly(self.reloaded, tca["frames"])
                solids = TopTools_IndexedMapOfShape()
                TopExp.MapShapes_s(assembly.shape, TopAbs_SOLID, solids)
                self.assertEqual(solids.Extent(), 2)
                common = BRepAlgoAPI_Common(solids.FindKey(1), solids.FindKey(2))
                self.assertTrue(common.IsDone())
                self.assertFalse(TopExp_Explorer(common.Shape(), TopAbs_SOLID).More())

    def test_sector_and_explicit_axial_planes(self):
        geom = self.pair.geometry()
        sector = build_straight_tooth_sector(geom, StraightCadSettings(.012, width_sections=3))
        self.assertTrue(sector.diagnostics["closed_solid"])
        self.assertEqual(sector.boundaries["end_inner"]["type"], "back_cone")
        settings = StraightCadSettings(.012, inner_axial_m=.047, outer_axial_m=.061)
        plane = build_straight_tooth_sector(geom, settings)
        self.assertEqual(plane.diagnostics["end_boundary"], "axial_planes")
        self.assertEqual(plane.boundaries["end_inner"]["z_m"], .047)
        self.assertEqual(plane.boundaries["end_outer"]["z_m"], .061)
        self.assertFalse(StraightCadSettings(.012, end_boundary="axial_planes").use_back_cones)
        with self.assertRaises(ValueError):
            StraightCadSettings(.012, end_boundary="back_cones", inner_axial_m=.047)
        with self.assertRaises(ValueError):
            StraightCadSettings(.012, support_depth_factor=1)
        with self.assertRaises(ValueError):
            build_straight_tooth_sector(geom, StraightCadSettings(.045))
