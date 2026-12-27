"""Check that the hull, palette, azimuth-turn, truss-structure, and component figures reach the native views."""

import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from designoptrs import (
    DesignBox, Scene3d, TrussApplicationDefinition, azimuth_rotation_frame, azimuth_rotation_frame_count,
    azimuth_rotation_gif, candidate_slice, color_palette_ibm, color_palette_okabe_ito, color_palette_tol,
    component_boxes_svg, component_regions_svg, convex_hull_scene, convex_hull_svg, movable_node_positions,
    truss_structure_svg, write_gif,
)
from designoptrs.contracts import AzimuthRotationOptions, FigureOptions, FloatArray

SVG = "{http://www.w3.org/2000/svg}svg"


def svg_size(text: str) -> tuple[float, float]:
    """Return the width and height of the root element of one SVG document."""
    root = ElementTree.fromstring(text)
    return float(root.attrib["width"]), float(root.attrib["height"])


class SceneAndPaletteBehavior(unittest.TestCase):
    """Keep supplied hull geometry, palette selections, and turn frames truthful and checked."""

    def test_convex_hull_figures_draw_the_supplied_facets(self) -> None:
        """`convex_hull_svg` and `convex_hull_scene` draw each supplied facet and reject malformed facets."""
        square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        plane = convex_hull_svg(square, [[0, 1], [1, 2], [2, 3], [3, 0]])
        self.assertEqual(ElementTree.fromstring(plane.svg).tag, SVG)
        self.assertEqual((plane.plotted, plane.skipped), (4, 0))
        line = convex_hull_svg([[0.0], [2.0], [1.0]], np.array([[0], [1]]))
        self.assertEqual((line.plotted, line.skipped), (2, 0))
        tetrahedron = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        scene = convex_hull_scene(tetrahedron, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        triangles = scene.definition["triangles"]
        self.assertEqual(len(triangles), 4)
        self.assertEqual({triangle["opacity"] for triangle in triangles}, {0.15})
        with self.assertRaisesRegex(ValueError, "use convex_hull_scene"):
            convex_hull_svg(tetrahedron, [[0, 1, 2]])
        with self.assertRaisesRegex(ValueError, "same number of indices"):
            convex_hull_svg(square, [[0, 1], [2]])

    def test_palettes_select_rows_in_request_order(self) -> None:
        """The palette functions select colors in request order and reject invalid requests."""
        ibm = color_palette_ibm()
        self.assertEqual(ibm.shape, (5, 3))
        np.testing.assert_array_equal(ibm[0], np.array([0x64, 0x8F, 0xFF]) / 255.0)
        np.testing.assert_array_equal(color_palette_ibm("BLUE"), ibm[:1])
        np.testing.assert_array_equal(color_palette_okabe_ito(["black", 1])[0], [0.0, 0.0, 0.0])
        self.assertEqual(color_palette_okabe_ito([]).shape, (0, 3))
        bright = color_palette_tol()
        np.testing.assert_array_equal(color_palette_tol([0, 7, -1]), bright[[0, 0, 6]])
        with self.assertRaisesRegex(ValueError, "zero-based integers or names"):
            color_palette_ibm(True)
        with self.assertRaisesRegex(ValueError, "zero-based integers or names"):
            color_palette_tol([0, False])
        with self.assertRaisesRegex(ValueError, "outside the 5 colors"):
            color_palette_ibm(5)
        with self.assertRaisesRegex(ValueError, "unknown Tol palette"):
            color_palette_tol(palette_type="brite")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "does not define color names"):
            color_palette_tol("blue", palette_type="sunset")

    def test_azimuth_turn_frames_share_one_size_and_write_a_gif(self) -> None:
        """Azimuth rotation frames share one size, and the GIF options reach the written file."""
        scene = Scene3d(lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]]}])
        rotation: AzimuthRotationOptions = {"duration": 1.0, "frames_per_second": 4.0, "initial_azimuth": 10.0, "elevation": 20.0}
        self.assertEqual(azimuth_rotation_frame_count(rotation), 4)
        self.assertEqual(azimuth_rotation_frame_count(), 150)
        frames = [azimuth_rotation_frame(scene, None, k, rotation=rotation) for k in range(4)]
        self.assertEqual([frame["index"] for frame in frames], [0, 1, 2, 3])
        np.testing.assert_allclose([frame["camera"]["azimuth"] for frame in frames], [10.0, 100.0, 190.0, 280.0])
        self.assertEqual({frame["camera"]["elevation"] for frame in frames}, {20.0})
        self.assertEqual(len({svg_size(frame["plot"].svg) for frame in frames}), 1)
        with self.assertRaisesRegex(ValueError, "outside the 4 frames"):
            azimuth_rotation_frame(scene, None, 4, rotation=rotation)
        with self.assertRaisesRegex(ValueError, "unknown rotation option: frames"):
            azimuth_rotation_frame_count({"frames": 4})  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory(prefix="designopt-azimuth-gif-") as directory:
            path = Path(directory) / "turn.gif"
            summary = azimuth_rotation_gif(scene, {"azimuth": 0.0}, path, rotation=rotation,
                                           figure={"width": 240, "height": 200},
                                           gif_options={"loop": 1, "duration": 100.0, "scale": 0.5})
            self.assertTrue(path.read_bytes().startswith(b"GIF89a"))
            self.assertEqual((summary["frame_count"], summary["delay_centiseconds"]), (4, 10))
            with self.assertRaisesRegex(ValueError, "unknown GIF option: fps"):
                azimuth_rotation_gif(scene, None, Path(directory) / "other.gif", gif_options={"fps": 4})  # type: ignore[arg-type]

    def test_gif_thread_count_keeps_the_file_bytes(self) -> None:
        """The GIF `workers` count does not change the file bytes, and zero workers raise ValueError."""
        scene = Scene3d(lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]]}])
        rotation: AzimuthRotationOptions = {"duration": 1.0, "frames_per_second": 6.0}
        figure: FigureOptions = {"width": 240, "height": 200}
        plots = [azimuth_rotation_frame(scene, None, k, rotation=rotation, figure=figure)["plot"] for k in range(6)]
        with tempfile.TemporaryDirectory(prefix="designopt-gif-workers-") as directory:
            folder = Path(directory)
            azimuth_rotation_gif(scene, None, folder / "turn.gif", rotation=rotation, figure=figure)
            azimuth_rotation_gif(scene, None, folder / "turn-1.gif", rotation=rotation, figure=figure,
                                 gif_options={"workers": 1})
            write_gif(folder / "list.gif", plots, frames_per_second=6.0)
            write_gif(folder / "list-1.gif", plots, frames_per_second=6.0, workers=1)
            self.assertEqual((folder / "turn-1.gif").read_bytes(), (folder / "turn.gif").read_bytes())
            self.assertEqual((folder / "list-1.gif").read_bytes(), (folder / "list.gif").read_bytes())
            with self.assertRaisesRegex(ValueError, "workers must be at least one"):
                write_gif(folder / "zero.gif", plots, workers=0)
            with self.assertRaisesRegex(ValueError, "workers must be at least one"):
                azimuth_rotation_gif(scene, None, folder / "zero.gif", gif_options={"workers": 0})


class StructureAndComponentFigureBehavior(unittest.TestCase):
    """Keep supplied truss designs and component layouts explicit in the structure and component figures."""

    def test_truss_structure_figure_draws_each_supplied_truss(self) -> None:
        """`truss_structure_svg` draws each supplied truss and rejects missing designs and unknown keys."""
        nodes = [[0.0, 0.0], [0.0, 1.0], [1.0, np.nan]]
        members = [[0, 2], [1, 2]]
        forces = [[0.0, 0.0], [0.0, 0.0], [0.0, -1.0]]
        supports = [[0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]]
        optimized = truss_structure_svg(nodes, members, node_forces=forces, prescribed_displacements=supports,
                                        optimized_design=[0.5], style={"show_legend": True, "show_supports": True})
        self.assertEqual((optimized.plotted, optimized.skipped), (2, 0))
        # A single truss is named only "truss": a name such as "optimized" would compare it with nothing.
        self.assertIn(">truss<", optimized.svg)
        self.assertNotIn("optimized truss", optimized.svg)
        self.assertIn("applied load", optimized.svg)
        moved = truss_structure_svg(nodes, members, initial_design=[0.2], optimized_design=[0.5],
                                    style={"show_node_movement": True, "fit_height": True})
        unmoved = truss_structure_svg(nodes, members, initial_design=[0.2], optimized_design=[0.5])
        self.assertNotEqual(moved.svg, unmoved.svg)
        samples = truss_structure_svg(nodes, members, initial_design=[0.2], sample_designs=[[0.3], [0.8]],
                                      style={"initial_options": {"truss_options": {"linestyle": "dashed"}}})
        self.assertEqual(samples.plotted, 6)
        with self.assertRaisesRegex(ValueError, "nothing to draw"):
            truss_structure_svg(nodes, members)
        with self.assertRaisesRegex(ValueError, "unknown truss deformation option: scale"):
            truss_structure_svg(nodes, members, optimized_design=[0.5], style={"optimized_options": {"scale": 2.0}})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "sample_displacements must have shape"):
            truss_structure_svg(nodes, members, sample_designs=[[0.3]], sample_displacements=np.zeros((1, 6)))
        definition = TrussApplicationDefinition(np.array(nodes), np.array(supports), np.array(forces), members)
        positions = movable_node_positions([[0.5], [0.25]], definition)
        self.assertEqual(positions.shape, (2, 3, 2))
        np.testing.assert_array_equal(positions[:, 2, 1], [0.5, 0.25])
        np.testing.assert_array_equal(positions[0, :2], [[0.0, 0.0], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "designs require 1 columns"):
            movable_node_positions([[0.5, 1.0]], definition)

    def test_component_figures_draw_each_component_in_its_own_coordinates(self) -> None:
        """The component figures draw each component in its own coordinates and reject a mixed overlay."""
        lower, upper = [0.0, 0.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]
        tiles = component_boxes_svg(lower, upper, [[0, 1], [2]], variable_names=["a", "b", "c", "d"])
        self.assertEqual(ElementTree.fromstring(tiles.svg).tag, SVG)
        self.assertEqual((tiles.plotted, tiles.skipped), (2, 0))
        overlay = component_boxes_svg(lower, upper, [[0, 1], [2, 3]], style={"overlay": True})
        self.assertEqual(overlay.plotted, 2)
        with self.assertRaisesRegex(ValueError, "overlay needs components"):
            component_boxes_svg(lower, upper, [[0, 1], [2]], style={"overlay": True})
        with self.assertRaisesRegex(ValueError, "unknown component plot option: layout"):
            component_boxes_svg(lower, upper, [[0, 1]], style={"layout": "grid"})  # type: ignore[arg-type]

        def inside_disk(samples: FloatArray) -> tuple[NDArray[np.bool_], FloatArray]:
            """Return membership and signed score of the disk of radius 0.4 around (0.5, 0.5)."""
            score = np.hypot(samples[:, 0] - 0.5, samples[:, 1] - 0.5) - 0.4
            return score <= 0.0, score

        box = DesignBox([0.0, 0.0], [1.0, 1.0])
        region = candidate_slice(box, box, [0, 1], [np.nan, np.nan], inside_disk, step_size=0.25)
        regions = component_regions_svg([region, region], variable_names=[["u", "v"], []], style={"columns": 2})
        self.assertEqual(ElementTree.fromstring(regions.svg).tag, SVG)
        self.assertGreater(regions.plotted, 0)
        with self.assertRaisesRegex(ValueError, "columns"):
            component_regions_svg([region], style={"overlay": True, "columns": 1})


if __name__ == "__main__":
    unittest.main()
