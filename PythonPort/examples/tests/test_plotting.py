"""Headless plotting contract tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.animation import FFMpegWriter, writers
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageSequence

from designopt.core.plotting import (
    format_figure_text,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
)
from designopt.sso import plot_box, plot_intervals
from designopt.surrogate import PolynomialSurrogate, plot_surrogate_boundary


class PlottingTests(unittest.TestCase):
    def setUp(self) -> None:
        """Retain figures owned by the caller or another fixture."""
        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test."""
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_box_artist_and_save(self) -> None:
        """Saving a plotted box writes both requested image formats."""
        figure, axes = plt.subplots()
        plot_box(axes, np.array([[0.0, 0.0], [1.0, 2.0]]))
        with tempfile.TemporaryDirectory() as folder:
            created = save_figure(figure, Path(folder) / "box", formats=("png", "svg"))
            self.assertEqual({path.suffix for path in created}, {".png", ".svg"})
            self.assertTrue(all(path.stat().st_size > 0 for path in created))

    def test_box_dimension_renderers_preserve_geometry_and_options(self) -> None:
        """One-, two-, and three-dimensional boxes use line or patch geometry."""

        figure = plt.figure()
        axes_1d = figure.add_subplot(131)
        (line,) = plot_box(
            axes_1d,
            np.array([[2.0], [5.0]]),
            y_value=3.0,
            color="red",
        )
        np.testing.assert_allclose(line.get_xdata(), [2.0, 5.0])
        np.testing.assert_allclose(line.get_ydata(), [3.0, 3.0])

        axes_2d = figure.add_subplot(132)
        (rectangle,) = plot_box(axes_2d, np.array([[1.0, 2.0], [4.0, 7.0]]))
        np.testing.assert_allclose(rectangle.get_xy(), [1.0, 2.0])
        self.assertEqual(rectangle.get_width(), 3.0)
        self.assertEqual(rectangle.get_height(), 5.0)
        self.assertEqual(rectangle.get_facecolor()[-1], 0.0)

        axes_3d = figure.add_subplot(133, projection="3d")
        (collection,) = plot_box(
            axes_3d,
            np.array([[1.0, 2.0, 3.0], [4.0, 7.0, 9.0]]),
            alpha=0.25,
        )
        self.assertIsInstance(collection, Poly3DCollection)
        self.assertIn(collection, axes_3d.collections)
        self.assertLessEqual(axes_3d.get_xlim()[0], 1.0)
        self.assertGreaterEqual(axes_3d.get_xlim()[1], 4.0)
        self.assertLessEqual(axes_3d.get_ylim()[0], 2.0)
        self.assertGreaterEqual(axes_3d.get_ylim()[1], 7.0)
        self.assertLessEqual(axes_3d.get_zlim()[0], 3.0)
        self.assertGreaterEqual(axes_3d.get_zlim()[1], 9.0)
        figure.canvas.draw()
        # Public polygon paths retain the projections of all eight box corners.
        corners = np.array(
            [
                [1, 2, 3],
                [1, 2, 9],
                [1, 7, 3],
                [1, 7, 9],
                [4, 2, 3],
                [4, 2, 9],
                [4, 7, 3],
                [4, 7, 9],
            ]
        )
        x, y, _ = proj3d.proj_transform(*corners.T, axes_3d.get_proj())
        vertices = np.vstack([path.vertices for path in collection.get_paths()])
        for point in np.column_stack((x, y)):
            self.assertTrue(np.any(np.linalg.norm(vertices - point, axis=1) < 1e-10))

    def test_design_interval_plot_applies_supplied_options(self) -> None:
        """Intervals show design ranges, corridor lines, values, and variable labels."""

        _figure, axes = plt.subplots()
        artists = plot_intervals(
            axes,
            np.array([[2.0, 12.0], [8.0, 18.0]]),
            design_space_lower_bound=[0.0, 10.0],
            design_space_upper_bound=[10.0, 20.0],
            variable_labels=["length", "width"],
            corridor_options={"color": "purple"},
            design_intervals_options={"color": "cyan"},
            text_formatting="%.1f",
        )
        self.assertTrue(artists)
        purple_lines = [line for line in axes.lines if line.get_color() == "purple"]
        self.assertTrue(purple_lines)
        purple_y_data = [line.get_ydata() for line in purple_lines]
        self.assertTrue(any(np.allclose(values, [0.2, 0.2]) for values in purple_y_data))
        self.assertTrue(any(np.allclose(values, [0.8, 0.8]) for values in purple_y_data))
        self.assertEqual(
            [label.get_text() for label in axes.get_xticklabels()],
            ["length", "width"],
        )
        self.assertLessEqual(
            {"2.0", "8.0", "12.0", "18.0"},
            {text.get_text() for text in axes.texts},
        )

        with self.assertRaisesRegex(ValueError, "inside"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [2.0, 2.0]]),
                design_space_lower_bound=0.5,
                design_space_upper_bound=3.0,
            )
        with self.assertRaisesRegex(ValueError, "labels"):
            plot_intervals(
                axes,
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                design_space_lower_bound=-1.0,
                design_space_upper_bound=2.0,
                variable_labels=["only one"],
            )

    def test_figure_activation_and_legend_filter_removed_artists(self) -> None:
        """Invalid graphics values fail and removed artists do not enter legends."""

        from designopt.core.plotting import activate_graphics_object, legend_valid

        _figure, axes = plt.subplots()
        first = axes.plot([0, 1], [0, 1])[0]
        removed = axes.plot([0, 1], [1, 0])[0]
        second = axes.plot([0, 1], [2, 3])[0]
        removed.remove()
        activate_graphics_object(axes)
        with self.assertRaises(TypeError):
            activate_graphics_object(42)  # type: ignore[arg-type]
        legend = legend_valid(
            axes,
            (first, None, removed, second),
            ("first", "empty", "removed", "second"),
            loc="upper left",
        )
        self.assertIsNotNone(legend)
        assert legend is not None
        self.assertEqual([text.get_text() for text in legend.get_texts()], ["first", "second"])

    def test_surrogate_boundary(self) -> None:
        """Quadratic interpolation locates both analytic roots of x squared equal to 0.25."""
        x = np.linspace(-1, 1, 10)[:, None]
        model = PolynomialSurrogate(2).fit(x, x**2)
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.25)
        self.assertGreaterEqual(len(artists), 1)
        self.assertTrue(all(artist.axes is axes for artist in artists))
        crossings = np.concatenate([artist.get_xdata() for artist in artists])
        # Linear interpolation on a 100-node grid has O(h^2) root error.
        np.testing.assert_allclose(np.sort(crossings), [-0.5, 0.5], atol=2e-4, rtol=0)

    def test_figure_text_size_position_and_print_option_contracts(self) -> None:
        """Figure text, size, position, and print options validate and format as documented."""

        figure, axes = plt.subplots()
        axes.plot([0, 1], [0, 1], label="series")
        axes.set_title("$title$")
        axes.legend()
        format_figure_text(
            figure,
            interpreter="none",
            text_font_size=8,
            axes_font_size=9,
            label_font_size=10,
            title_font_size=11,
            legend_font_size=12,
            use_minimum_font_size=False,
        )
        self.assertEqual(axes.title.get_fontsize(), 11)
        self.assertFalse(axes.title.get_parse_math())
        set_figure_size(figure, [320, 240], units="pixels", position=[20, 30])
        assert_allclose = np.testing.assert_allclose
        assert_allclose(figure.get_size_inches() * figure.dpi, [320, 240])
        with tempfile.TemporaryDirectory() as folder:
            created = save_print_figure(
                figure,
                Path(folder) / "print",
                print_format=("png", "pdf"),
                resolution=72,
            )
            self.assertEqual({path.suffix for path in created}, {".png", ".pdf"})
            self.assertTrue(all(path.is_file() for path in created))
            with self.assertRaisesRegex(ValueError, "page_layout"):
                save_print_figure(
                    figure,
                    Path(folder) / "unsupported-page",
                    print_format=("pdf",),
                    page_layout="bestfit",
                )
            with self.assertRaisesRegex(ValueError, "require PDF"):
                save_print_figure(
                    figure,
                    Path(folder) / "bad-page",
                    print_format=("png",),
                    page_layout="fillpage",
                )
            with self.assertRaisesRegex(ValueError, "EPS-specific"):
                save_print_figure(
                    figure,
                    Path(folder) / "bad-eps",
                    print_format=("png",),
                    eps_level=2,
                )
            with self.assertRaisesRegex(ValueError, "renderer"):
                save_print_figure(
                    figure,
                    Path(folder) / "bad-renderer",
                    print_format=("pdf",),
                    renderer="painters",
                    content_type="vector",
                )

    def test_rotation_gif_options_frame_validation_and_state_restoration(self) -> None:
        """The animation facade supports its documented timing, view, and option contracts."""

        figure = plt.figure()
        axes = figure.add_subplot(111, projection="3d")
        axes.plot([0, 1], [0, 1], [0, 1])
        original = (axes.elev, axes.azim)
        with tempfile.TemporaryDirectory() as folder:
            output = save_gif_video_3d_azimuth_rotation(
                figure,
                Path(folder) / "rotation",
                axes=axes,
                initial_azimuth=45,
                elevation=30,
                duration=1,
                frames_per_second=2,
                save_video=False,
                gif_writer_options={"LoopCount": 0, "optimize": False},
            )
            self.assertIsInstance(output, Path)
            assert isinstance(output, Path)
            self.assertTrue(output.is_file())
            with Image.open(output) as animation:
                self.assertEqual(animation.n_frames, 2)
                self.assertEqual(animation.info["loop"], 0)
                frames = []
                for frame in ImageSequence.Iterator(animation):
                    self.assertEqual(frame.info["duration"], 500)
                    pixels = np.asarray(frame.convert("RGB"))
                    self.assertTrue(np.any(np.ptp(pixels.reshape(-1, 3), axis=0) > 0))
                    frames.append(pixels.copy())
                self.assertFalse(np.array_equal(frames[0], frames[1]))
        self.assertEqual((axes.elev, axes.azim), original)
        with self.assertRaisesRegex(ValueError, "at least one"):
            save_gif_video_3d_azimuth_rotation(
                figure, "unused", axes=axes, save_gif=False, save_video=False
            )
        with self.assertRaisesRegex(ValueError, "rounded frame count"):
            save_gif_video_3d_azimuth_rotation(
                figure, "unused", axes=axes, duration=0.1, frames_per_second=1
            )
        with self.assertRaisesRegex(ValueError, "name/value"):
            save_gif_video_3d_azimuth_rotation(
                figure, "unused", axes=axes, gif_writer_options=("Quality",)
            )

    @pytest.mark.slow
    @unittest.skipUnless(writers.is_available("ffmpeg"), "Optional video lane requires FFmpeg")
    def test_rotation_video_profile(self) -> None:
        """Optional slow lane requires FFmpeg and decodes the exported MPEG-4 frame."""

        figure = plt.figure()
        axes = figure.add_subplot(111, projection="3d")
        axes.plot([0, 1], [0, 1], [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            output = save_gif_video_3d_azimuth_rotation(
                figure,
                Path(folder) / "rotation",
                axes=axes,
                duration=1,
                frames_per_second=1,
                save_gif=False,
                save_video=True,
                video_writer_profile="MPEG-4",
                video_writer_options={"bitrate": 200},
            )
            self.assertIsInstance(output, Path)
            assert isinstance(output, Path)
            self.assertEqual(output.suffix, ".mp4")
            self.assertTrue(output.is_file())
            decoded = subprocess.run(
                [
                    FFMpegWriter.bin_path(),
                    "-v",
                    "error",
                    "-i",
                    str(output),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
            with Image.open(BytesIO(decoded.stdout)) as frame:
                self.assertGreater(frame.width, 0)
                self.assertGreater(frame.height, 0)
                pixels = np.asarray(frame.convert("RGB")).reshape(-1, 3)
                self.assertTrue(np.any(np.ptp(pixels, axis=0) > 0))


if __name__ == "__main__":
    unittest.main()
