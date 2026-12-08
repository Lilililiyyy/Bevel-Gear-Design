"""小网格验证共享边的相容二分及保护条件。"""

from collections import Counter
from importlib.util import find_spec
from itertools import combinations
import unittest

from bevel_gear.elasticity import TetraMesh
from bevel_gear.native_edge_refinement import bisect_native_boundary_edge


@unittest.skipUnless(find_spec('numpy') is not None, '需要 NumPy')
class NativeEdgeRefinementTests(unittest.TestCase):
    @staticmethod
    def _boundary_keys(tetrahedra):
        incidents = Counter(tuple(sorted(face)) for tetrahedron in tetrahedra
            for face in combinations(tetrahedron, 3))
        return {key for key, count in incidents.items() if count == 1}

    def _mesh(self):
        import numpy as np

        nodes = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 0),
            (4, 0, 0), (5, 0, 0), (4, 1, 0), (4, 0, 1)], dtype=float)*1e-3
        tetrahedra = np.array([(0, 1, 2, 3), (0, 1, 4, 3), (5, 6, 7, 8)], dtype=np.int32)
        faces = sorted(self._boundary_keys(tetrahedra.tolist()))
        boundary = np.array([face[::-1] for face in faces], dtype=np.int32)
        return TetraMesh(nodes, tetrahedra, boundary, np.arange(10, 10+len(boundary)))

    def test_shared_tetrahedra_and_external_faces_split_together(self):
        import numpy as np

        mesh = self._mesh()
        point = [5e-4, 0., -2e-6]
        result, receipt = bisect_native_boundary_edge(mesh, (1, 0), point, maximum_offset_m=3e-6)
        self.assertEqual(receipt['new_node_id'], 9)
        self.assertEqual(receipt['new_node_m'], point)
        self.assertEqual(receipt['replaced_tetrahedron_count'], 2)
        self.assertGreater(receipt['minimum_child_to_parent_volume_ratio'], 0.)
        self.assertEqual(result.tetrahedra.dtype, mesh.tetrahedra.dtype)
        self.assertEqual(result.boundary_triangles.dtype, mesh.boundary_triangles.dtype)
        np.testing.assert_array_equal(result.nodes_m[:-1], mesh.nodes_m)
        np.testing.assert_array_equal(result.tetrahedra[2], mesh.tetrahedra[2])
        self.assertEqual(self._boundary_keys(result.tetrahedra.tolist()),
            {tuple(sorted(face)) for face in result.boundary_triangles.tolist()})
        for row in receipt['replaced_boundary_faces']:
            old = row['original_boundary_index']
            new = row['child_boundary_indices']
            self.assertEqual(mesh.boundary_triangles[old].tolist(), row['original_triangle_node_ids'])
            self.assertEqual(result.boundary_triangles[new].tolist(), row['child_triangle_node_ids'])
            self.assertEqual(result.boundary_tags[new].tolist(), [int(mesh.boundary_tags[old])]*2)
        self.assertEqual(len(mesh.nodes_m), 9)
        self.assertEqual(len(mesh.tetrahedra), 3)
        self.assertNotIn('mesh_modified_by_local_edge_bisection', mesh.metadata)

    def test_adjacent_edges_can_be_split_in_sequence(self):
        mesh = self._mesh()
        first, first_receipt = bisect_native_boundary_edge(
            mesh, (0, 1), [5e-4, 0., -2e-6], maximum_offset_m=3e-6)
        result, second_receipt = bisect_native_boundary_edge(
            first, (0, 3), [0., 0., 5e-4], maximum_offset_m=0.)
        self.assertEqual(first_receipt['new_node_id']+1, second_receipt['new_node_id'])
        self.assertEqual(self._boundary_keys(result.tetrahedra.tolist()),
            {tuple(sorted(face)) for face in result.boundary_triangles.tolist()})
        self.assertEqual(len(result.boundary_triangles), len(mesh.boundary_triangles)+4)

    def test_rejects_flip_and_bad_cad_point(self):
        mesh = self._mesh()
        with self.assertRaisesRegex(ValueError, '离弦距离'):
            bisect_native_boundary_edge(mesh, (0, 1), [5e-4, 0., -4e-6], maximum_offset_m=3e-6)
        with self.assertRaisesRegex(ValueError, '端点之间'):
            bisect_native_boundary_edge(mesh, (0, 1), [1.1e-3, 0., 0.], maximum_offset_m=3e-6)
        with self.assertRaisesRegex(ValueError, '子单元反向'):
            bisect_native_boundary_edge(mesh, (0, 1), [5e-4, 1e-3, 1e-3], maximum_offset_m=2e-3)

    def test_rejects_missing_original_external_face(self):
        mesh = self._mesh()
        position = next(i for i, face in enumerate(mesh.boundary_triangles) if {0, 1}.issubset(face))
        mask = [i for i in range(len(mesh.boundary_triangles)) if i != position]
        mesh.boundary_triangles = mesh.boundary_triangles[mask]
        mesh.boundary_tags = mesh.boundary_tags[mask]
        with self.assertRaisesRegex(ValueError, '真实外表三角面不一致'):
            bisect_native_boundary_edge(mesh, (0, 1), [5e-4, 0., 0.], maximum_offset_m=0.)


if __name__ == '__main__':
    unittest.main()
