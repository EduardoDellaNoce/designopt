"""Check the native figure options that every plot function reads, and the renamed figure keywords."""

import json
import unittest
from xml.etree import ElementTree

import numpy as np

from designoptrs import Scene3d, diagnostic_svg, history_svg, history_xy_svg, truss_diagnostic_svg
from designoptrs.contracts import HistoryLineName, Series2d

SVG = "{http://www.w3.org/2000/svg}svg"


class NativeFigureOptionBehavior(unittest.TestCase):
    """Keep each new figure option effective and each invalid value explicit."""

    def test_axis_scales_omit_values_without_a_position_and_need_their_threshold(self) -> None:
        """Axis scales omit values without a position, and the symlog threshold rule rejects a wrong combination."""
        values = [1.0, 10.0, 100.0, 0.0]
        self.assertEqual(history_svg(values).skipped, 0)
        # Zero has no position on a logarithmic axis.
        self.assertEqual(history_svg(values, axes={"y_scale": "log"}).skipped, 1)
        symlog = history_svg(values, axes={"y_scale": "symlog", "y_linear_threshold": 1.0})
        self.assertEqual(symlog.skipped, 0)
        self.assertIn("linear up to 1, logarithmic above", symlog.svg)
        with self.assertRaisesRegex(ValueError, "y_scale symlog needs y_linear_threshold"):
            history_svg(values, axes={"y_scale": "symlog"})
        with self.assertRaisesRegex(ValueError, "x_linear_threshold needs x_scale symlog"):
            history_svg(values, axes={"x_linear_threshold": 1.0})
        with self.assertRaisesRegex(ValueError, "x_scale must be linear, log, or symlog"):
            history_svg(values, axes={"x_scale": "logarithmic"})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown figure option: y_scale"):
            history_svg(values, figure={"y_scale": "log"})  # type: ignore[arg-type]

    def test_text_sizes_interpreter_and_figure_size_reach_the_svg(self) -> None:
        """The text-size, `interpreter`, and `figure_size` keys of `FigureOptions` reach the SVG."""
        values = [3.0, 2.0, 1.0]
        sized = history_svg(values, figure={"title": "volume (m^3)", "title_font_size": 30.0})
        self.assertIn('font-size="30"', sized.svg)
        self.assertIn("baseline-shift", sized.svg)
        literal = history_svg(values, figure={"title": "volume (m^3)", "interpreter": "none"})
        self.assertIn("m^3", literal.svg)
        self.assertNotIn("baseline-shift", literal.svg)
        physical = ElementTree.fromstring(
            history_svg(values, figure={"figure_size": (4.0, 3.0), "figure_size_units": "in"}).svg)
        # A physical size converts at 100 pixels per inch.
        self.assertEqual((float(physical.attrib["width"]), float(physical.attrib["height"])), (400.0, 300.0))
        with self.assertRaisesRegex(ValueError, "interpreter must be tex or none"):
            history_svg(values, figure={"interpreter": "latex"})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "font sizes must be finite and positive"):
            history_svg(values, figure={"legend_font_size": 0.0})
        with self.assertRaisesRegex(ValueError, "figure_size cannot be combined with width or height"):
            history_svg(values, figure={"figure_size": (400.0, 300.0), "width": 400})
        with self.assertRaisesRegex(ValueError, "figure_size_units needs figure_size"):
            history_svg(values, figure={"figure_size_units": "cm"})

    def test_history_lines_take_the_designoptpy_names(self) -> None:
        """history_xy_svg draws the "line", "stairs", and "stem" styles, and the former names raise ValueError."""
        coordinates, values = [0.0, 1.0, 2.0], [3.0, float("nan"), 1.0]
        styles: list[HistoryLineName] = ["line", "stairs", "stem"]
        for line in styles:
            plot = history_xy_svg(coordinates, values, line=line)
            self.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)
            self.assertEqual((plot.plotted, plot.skipped), (2, 1))
        for old in ["straight", "step"]:
            with self.assertRaisesRegex(ValueError, "history line must be line, stairs, or stem"):
                history_xy_svg(coordinates, values, line=old)  # type: ignore[arg-type]

    def test_truss_figure_takes_renamed_fields_and_layer_styles(self) -> None:
        """The truss figure takes its keywords and nested layer and label styles, and rejects unknown keys."""
        nodes = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
        members = [[0, 1], [1, 2]]
        plot = truss_diagnostic_svg(nodes, members, cross_section_areas=[1.0, 2.0],
            element_response=[5.0, float("nan")], node_displacements=np.zeros((3, 2)))
        self.assertEqual((plot.plotted, plot.skipped), (1, 1))
        styled = truss_diagnostic_svg(nodes, members, style={
            "show_node_numbers": True,
            "show_bar_numbers": True, "minimum_linewidth": 1.0, "maximum_linewidth": 4.0,
            "truss_options": {"linestyle": "dashed"},
            "undeformed_options": {"color": [255, 0, 0], "linestyle": "dotted", "linewidth": None},
            "bar_number_options": {"fontsize": 21.0, "bbox": False}})
        self.assertIn("#ff0000", styled.svg)
        self.assertIn('font-size="21"', styled.svg)
        # Compression is hollow by default (a white core) and dashed on request.
        signed = [-1.0, 1.0]
        core = r'<path d="[^"]*" stroke="#ffffff"'
        self.assertRegex(truss_diagnostic_svg(nodes, members, element_response=signed).svg, core)
        dashed = truss_diagnostic_svg(nodes, members, element_response=signed,
            style={"compression_style": "dashed"})
        self.assertNotRegex(dashed.svg, core)
        self.assertIn("stroke-dasharray", dashed.svg)
        with self.assertRaisesRegex(ValueError, "compression_style must be hollow, dashed, or solid"):
            truss_diagnostic_svg(nodes, members, style={"compression_style": "--"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            truss_diagnostic_svg(nodes, members, areas=[1.0, 2.0])  # type: ignore[call-arg]
        with self.assertRaisesRegex(ValueError, "unknown truss plot option: member_numbers"):
            truss_diagnostic_svg(nodes, members, style={"member_numbers": True})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown truss line option: width"):
            truss_diagnostic_svg(nodes, members, style={"truss_options": {"width": 2.0}})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "unknown truss label option: size"):
            truss_diagnostic_svg(nodes, members, style={"bar_number_options": {"size": 2.0}})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "line pattern must be solid, dashed, or dotted"):
            truss_diagnostic_svg(nodes, members, style={"deformed_options": {"linestyle": "--"}})  # type: ignore[arg-type]

    def test_legend_columns_note_bar_camera_and_key_room_reach_the_svg(self) -> None:
        """The legend columns, note, bar style, `z_axis_left`, and truss key room change the figure."""
        series: list[Series2d] = [
            {"points": [[0.0, float(k)], [1.0, float(k) + 1.0]], "label": f"series {k}"} for k in range(3)
        ]
        rows = diagnostic_svg(series, axes={"legend_columns": 1})
        self.assertNotEqual(rows.svg, diagnostic_svg(series).svg)
        with self.assertRaisesRegex(ValueError, "legend_columns must be at least 1"):
            diagnostic_svg(series, axes={"legend_columns": 0})
        self.assertIn("rule of the figure", diagnostic_svg(series, note="rule of the figure").svg)
        bar = diagnostic_svg([{"points": [[0.0, 1.0], [2.0, 1.0]], "style": "bar"}])
        self.assertEqual((bar.plotted, bar.skipped), (2, 0))
        scene = Scene3d(points=[{"position": [0.0, 0.0, 0.0]}, {"position": [1.0, 2.0, 3.0]}])
        # At azimuth -45 degrees the z-axis is on the right by default.
        left = scene.svg(camera={"azimuth": -45.0, "z_axis_left": True}).svg
        self.assertNotEqual(left, scene.svg(camera={"azimuth": -45.0}).svg)
        nodes = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.5]]
        members = [[0, 1], [1, 2]]
        response = [1.0, -1.0]
        keyed = truss_diagnostic_svg(nodes, members, element_response=response,
                                     style={"key_room": [((-1000.0, 1000.0), "a much longer key label")]})
        self.assertNotEqual(keyed.svg, truss_diagnostic_svg(nodes, members, element_response=response).svg)

    def test_scene_axis_limits_and_title_are_kept_and_drawn(self) -> None:
        """The `axis_limits` and `title` of `Scene3d` reach its definition and its SVG."""
        limits = [[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]
        scene = Scene3d(points=[{"position": [0.5, 0.5, 0.5]}], axis_limits=limits, title="design space")
        self.assertEqual(scene.definition["axis_limits"], limits)
        self.assertEqual(scene.definition["title"], "design space")
        self.assertIn("design space", scene.svg().svg)
        plain = Scene3d(lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "pattern": "dotted"}])
        self.assertIsNone(plain.definition["axis_limits"])
        self.assertEqual(plain.definition["title"], "")
        self.assertEqual(plain.definition["lines"][0]["pattern"], "dotted")

    def test_scene_marks_layers_and_counts_reach_the_figure(self) -> None:
        """Point glyphs and roles, line layers, and legend counts reach the definition and the count note."""
        scene = Scene3d(
            points=[{"position": [0.0, 0.0, 0.0]},
                    {"position": [float("nan"), 0.0, 0.0]},
                    {"position": [0.0, 0.0, 0.0], "marker": "ring", "role": "mark", "opacity": 0.5}],
            lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "pattern": "dashed", "layer": "reference"}],
            legend=[{"label": "design", "symbol": "point", "count": True}],
        )
        definition = scene.definition
        self.assertEqual((definition["points"][2]["marker"], definition["points"][2]["role"]), ("ring", "mark"))
        self.assertEqual(definition["lines"][0]["layer"], "reference")
        self.assertTrue(definition["legend"][0]["count"])
        self.assertIn("designs shown: 1; omitted as nonfinite: 1", scene.svg().svg)
        with self.assertRaisesRegex(ValueError, "marker must be disc, ring, or cross"):
            Scene3d(points=[{"position": [0.0, 0.0, 0.0], "marker": "square"}])  # type: ignore[typeddict-item]

    def test_scene_marker_role_and_layer_follow_the_choice_name_rule(self) -> None:
        """Scene marker, role, and layer names ignore letter case and read back in their canonical spelling."""
        scene = Scene3d(
            points=[{"position": [0.0, 0.0, 0.0], "marker": "RING", "role": "Mark"}],  # type: ignore[typeddict-item]
            lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "layer": "REFERENCE"}],  # type: ignore[typeddict-item]
        )
        definition = scene.definition
        self.assertEqual((definition["points"][0]["marker"], definition["points"][0]["role"]), ("ring", "mark"))
        self.assertEqual(definition["lines"][0]["layer"], "reference")
        again = Scene3d(points=definition["points"], lines=definition["lines"])
        self.assertEqual(again.definition["points"], definition["points"])
        self.assertEqual(again.definition["lines"], definition["lines"])

    def test_scene_definition_colors_are_json_integer_lists(self) -> None:
        """Every `Scene3d.definition` color is a list of three integers, so the definition survives JSON."""
        scene = Scene3d(
            points=[{"position": [0.5, 0.5, 0.5], "color": [10, 20, 30]}],
            lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "color": [40, 50, 60]}],
            triangles=[{"points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "color": [70, 80, 90]}],
            legend=[{"label": "box", "color": [200, 210, 255], "symbol": "surface"}],
        )
        # PyO3 turns a native [u8; 3] color into bytes, which json.dumps rejects.
        definition = scene.definition
        self.assertEqual(definition["points"][0]["color"], [10, 20, 30])
        self.assertEqual(definition["lines"][0]["color"], [40, 50, 60])
        self.assertEqual(definition["triangles"][0]["color"], [70, 80, 90])
        self.assertEqual(definition["legend"][0]["color"], [200, 210, 255])
        self.assertEqual(json.loads(json.dumps(definition)), definition)


if __name__ == "__main__":
    unittest.main()
