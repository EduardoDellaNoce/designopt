"""Check the native figure options that every plot function reads, and the renamed figure keywords."""

import json
import unittest
from xml.etree import ElementTree

import numpy as np

from designoptrs import Scene3d, history_svg, history_xy_svg, truss_diagnostic_svg

SVG = "{http://www.w3.org/2000/svg}svg"


class NativeFigureOptionBehavior(unittest.TestCase):
    """Keep each new figure option effective and each invalid value explicit."""

    def test_axis_scales_omit_values_without_a_position_and_need_their_threshold(self) -> None:
        """Protect the `x_scale`/`y_scale` keys and their `*_linear_threshold` rule.

        A zero value has no position on a logarithmic axis, so it is omitted and counted in
        `skipped`; the linear default draws it. `"symlog"` without its threshold, a threshold with
        another scale, and an unknown scale name raise ValueError instead of being ignored.
        """
        values = [1.0, 10.0, 100.0, 0.0]
        self.assertEqual(history_svg(values).skipped, 0)
        self.assertEqual(history_svg(values, options={"y_scale": "log"}).skipped, 1)
        symlog = history_svg(values, options={"y_scale": "symlog", "y_linear_threshold": 1.0})
        self.assertEqual(symlog.skipped, 0)
        self.assertIn("linear up to 1, logarithmic above", symlog.svg)
        with self.assertRaisesRegex(ValueError, "y_scale symlog needs y_linear_threshold"):
            history_svg(values, options={"y_scale": "symlog"})
        with self.assertRaisesRegex(ValueError, "x_linear_threshold needs x_scale symlog"):
            history_svg(values, options={"x_linear_threshold": 1.0})
        with self.assertRaisesRegex(ValueError, "x_scale must be linear, log, or symlog"):
            history_svg(values, options={"x_scale": "logarithmic"})

    def test_text_sizes_interpreter_and_figure_size_reach_the_svg(self) -> None:
        """Protect the text-size, `interpreter`, and `figure_size` keys of `PlotOptions`.

        The title size reaches the SVG text, `"none"` keeps a caret literally while the default
        `"tex"` writes a superscript, and a physical size converts at 96 pixels per inch. `"latex"`,
        a nonpositive size, and `figure_size` together with `width` raise ValueError.
        """
        values = [3.0, 2.0, 1.0]
        sized = history_svg(values, options={"title": "volume (m^3)", "title_font_size": 30.0})
        self.assertIn('font-size="30"', sized.svg)
        self.assertIn("baseline-shift", sized.svg)
        literal = history_svg(values, options={"title": "volume (m^3)", "interpreter": "none"})
        self.assertIn("m^3", literal.svg)
        self.assertNotIn("baseline-shift", literal.svg)
        physical = ElementTree.fromstring(
            history_svg(values, options={"figure_size": [4.0, 3.0], "figure_size_units": "in"}).svg)
        self.assertEqual((float(physical.attrib["width"]), float(physical.attrib["height"])), (384.0, 288.0))
        with self.assertRaisesRegex(ValueError, "interpreter must be tex or none"):
            history_svg(values, options={"interpreter": "latex"})
        with self.assertRaisesRegex(ValueError, "font sizes must be finite and positive"):
            history_svg(values, options={"legend_font_size": 0.0})
        with self.assertRaisesRegex(ValueError, "figure_size cannot be combined with width or height"):
            history_svg(values, options={"figure_size": [400.0, 300.0], "width": 400})
        with self.assertRaisesRegex(ValueError, "figure_size_units needs figure_size"):
            history_svg(values, options={"figure_size_units": "cm"})

    def test_history_lines_take_the_designoptpy_names(self) -> None:
        """Protect rename 1 of `history_xy_svg(line=...)` and the new `"stem"` value.

        `"line"`, `"stairs"`, and `"stem"` draw valid SVG with the same counts; the old names
        `"straight"` and `"step"` raise ValueError and have no alias.
        """
        coordinates, values = [0.0, 1.0, 2.0], [3.0, float("nan"), 1.0]
        for line in ["line", "stairs", "stem"]:
            plot = history_xy_svg(coordinates, values, line=line)
            self.assertEqual(ElementTree.fromstring(plot.svg).tag, SVG)
            self.assertEqual((plot.plotted, plot.skipped), (2, 1))
        for old in ["straight", "step"]:
            with self.assertRaisesRegex(ValueError, "history line must be line, stairs, or stem"):
                history_xy_svg(coordinates, values, line=old)

    def test_truss_figure_takes_renamed_fields_and_layer_styles(self) -> None:
        """Protect rename 2 of the truss figure and the nested layer and label styles.

        The renamed keywords reach the native record (a missing response is counted), a layer color
        and the label font size reach the SVG, and the old names and unknown nested keys raise
        ValueError or TypeError instead of being ignored.
        """
        nodes = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]
        members = [[0, 1], [1, 2]]
        plot = truss_diagnostic_svg(nodes, members, cross_section_areas=[1.0, 2.0],
            element_response=[5.0, float("nan")], node_displacements=np.zeros((3, 2)))
        self.assertEqual((plot.plotted, plot.skipped), (1, 1))
        styled = truss_diagnostic_svg(nodes, members, style={
            "show_bar_numbers": True, "minimum_linewidth": 1.0, "maximum_linewidth": 4.0,
            "truss_options": {"linestyle": "dashed"},
            "undeformed_options": {"color": [255, 0, 0], "linestyle": "dotted", "linewidth": None},
            "bar_number_options": {"fontsize": 21.0, "bbox": False}})
        self.assertIn("#ff0000", styled.svg)
        self.assertIn('font-size="21"', styled.svg)
        with self.assertRaises(TypeError):
            truss_diagnostic_svg(nodes, members, areas=[1.0, 2.0])  # type: ignore[call-arg]
        with self.assertRaisesRegex(ValueError, "unknown truss plot option: member_numbers"):
            truss_diagnostic_svg(nodes, members, style={"member_numbers": True})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "unknown truss line option: width"):
            truss_diagnostic_svg(nodes, members, style={"truss_options": {"width": 2.0}})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "unknown truss label option: size"):
            truss_diagnostic_svg(nodes, members, style={"bar_number_options": {"size": 2.0}})  # type: ignore[typeddict-unknown-key]
        with self.assertRaisesRegex(ValueError, "line pattern must be solid, dashed, or dotted"):
            truss_diagnostic_svg(nodes, members, style={"deformed_options": {"linestyle": "--"}})  # type: ignore[typeddict-item]

    def test_scene_axis_limits_and_title_are_kept_and_drawn(self) -> None:
        """Protect the `axis_limits` and `title` fields of `Scene3d`.

        Both reach the native scene: `definition` returns them, and the title appears in the SVG.
        A scene without them keeps None and an empty title.
        """
        limits = [[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]]
        scene = Scene3d(points=[{"position": [0.5, 0.5, 0.5]}], axis_limits=limits, title="design space")
        self.assertEqual(scene.definition["axis_limits"], limits)
        self.assertEqual(scene.definition["title"], "design space")
        self.assertIn("design space", scene.svg().svg)
        plain = Scene3d(lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "pattern": "dotted"}])
        self.assertIsNone(plain.definition["axis_limits"])
        self.assertEqual(plain.definition["title"], "")
        self.assertEqual(plain.definition["lines"][0]["pattern"], "dotted")

    def test_scene_definition_colors_are_json_integer_lists(self) -> None:
        """Protect the plain-data form of the `Scene3d.definition` colors.

        PyO3 turns a native `[u8; 3]` color into `bytes`, so `json.dumps` of a definition failed. Each point, line,
        triangle, and legend color must come back as a list of three integers, and the definition must survive JSON.
        """
        scene = Scene3d(
            points=[{"position": [0.5, 0.5, 0.5], "color": [10, 20, 30]}],
            lines=[{"points": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], "color": [40, 50, 60]}],
            triangles=[{"points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], "color": [70, 80, 90]}],
            legend=[{"label": "box", "color": [200, 210, 255], "symbol": "surface"}],
        )
        definition = scene.definition
        self.assertEqual(definition["points"][0]["color"], [10, 20, 30])
        self.assertEqual(definition["lines"][0]["color"], [40, 50, 60])
        self.assertEqual(definition["triangles"][0]["color"], [70, 80, 90])
        self.assertEqual(definition["legend"][0]["color"], [200, 210, 255])
        self.assertEqual(json.loads(json.dumps(definition)), definition)


if __name__ == "__main__":
    unittest.main()
