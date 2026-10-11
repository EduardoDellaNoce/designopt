"""Check figure controls and animation exports without interactive display.

Tests use caller-owned figures and restore or close the graphics resources they create.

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
from matplotlib.animation import FFMpegWriter
from PIL import Image, ImageSequence

from designopt.core.plotting import (
    format_figure_text,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
)


class PlottingTests(unittest.TestCase):
    """Check public behavior implemented by this package."""

    def setUp(self) -> None:
        """Record pre-existing figures so test cleanup can preserve them."""
        self.original_figures = set(plt.get_fignums())

    def tearDown(self) -> None:
        """Close only figures created by this test.

        Cleanup after a test is teardown. Closing only newly created figures releases this
        test's resources while preserving figures that existed before setup.
        """
        for number in set(plt.get_fignums()) - self.original_figures:
            plt.close(number)

    def test_figure_activation_returns_the_supplied_axes(self) -> None:
        """Activating axes returns the caller's existing graphics object."""

        from designopt.core.plotting import activate_graphics_object

        _figure, axes = plt.subplots()
        self.assertIs(activate_graphics_object(axes), axes)

    def test_figure_activation_rejects_invalid_graphics_objects(self) -> None:
        """A non-graphics input identifies the graphics_object parameter."""

        from designopt.core.plotting import activate_graphics_object

        with self.assertRaisesRegex(TypeError, "graphics_object"):
            activate_graphics_object(42)  # type: ignore[arg-type]

    def test_legend_excludes_missing_and_removed_artists(self) -> None:
        """Only attached artists contribute their supplied labels to the legend."""

        from designopt.core.plotting import legend_valid

        _figure, axes = plt.subplots()
        first = axes.plot([0, 1], [0, 1])[0]
        removed = axes.plot([0, 1], [1, 0])[0]
        second = axes.plot([0, 1], [2, 3])[0]
        removed.remove()
        accepted_labels = ("increasing sample", "shifted sample")
        rejected_labels = ("unavailable sample", "detached sample")
        legend = legend_valid(
            axes,
            (first, None, removed, second),
            (accepted_labels[0], rejected_labels[0], rejected_labels[1], accepted_labels[1]),
            loc="upper left",
        )
        self.assertIsNotNone(legend)
        assert legend is not None
        visible_labels = {text.get_text() for text in legend.get_texts()}
        self.assertTrue(set(accepted_labels).issubset(visible_labels))
        self.assertTrue(set(rejected_labels).isdisjoint(visible_labels))

    def test_figure_text_formatting_applies_title_size_and_interpreter(self) -> None:
        """The selected title receives its explicit font size and literal-text setting."""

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
        np.testing.assert_allclose(axes.title.get_fontsize(), 11, rtol=1e-12)
        self.assertFalse(axes.title.get_parse_math())

    def test_figure_size_uses_requested_pixel_dimensions(self) -> None:
        """Pixel size converts through the selected figure's dots-per-inch resolution."""

        figure, _axes = plt.subplots()
        set_figure_size(figure, [320, 240], units="pixels", position=[20, 30])
        np.testing.assert_allclose(figure.get_size_inches() * figure.dpi, [320, 240])

    def test_print_export_creates_each_requested_format(self) -> None:
        """A single request writes both raster PNG and vector PDF output files."""

        figure, axes = plt.subplots()
        axes.plot([0, 1], [0, 1])
        with tempfile.TemporaryDirectory() as folder:
            created = save_print_figure(
                figure,
                Path(folder) / "print",
                print_format=("png", "pdf"),
                resolution=72,
            )
            self.assertEqual({path.suffix for path in created}, {".png", ".pdf"})
            self.assertTrue(all(path.is_file() for path in created))

    def test_print_export_rejects_unsupported_option_combinations(self) -> None:
        """Each invalid request identifies its unsupported layout, format, or renderer policy."""

        figure, _axes = plt.subplots()
        invalid_options = (
            ({"print_format": ("pdf",), "page_layout": "bestfit"}, "page_layout"),
            ({"print_format": ("png",), "page_layout": "fillpage"}, "PDF"),
            ({"print_format": ("png",), "eps_level": 2}, "EPS"),
            (
                {"print_format": ("pdf",), "renderer": "painters", "content_type": "vector"},
                "renderer",
            ),
        )
        with tempfile.TemporaryDirectory() as folder:
            for options, token in invalid_options:
                with self.subTest(token=token), self.assertRaisesRegex(ValueError, token):
                    save_print_figure(figure, Path(folder) / "invalid", **options)

    def test_rotation_gif_encodes_timing_and_restores_view(self) -> None:
        """The requested frames encode timing while export restores the caller's view."""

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
        np.testing.assert_allclose((axes.elev, axes.azim), original, rtol=1e-12, atol=1e-12)

    def test_rotation_export_rejects_invalid_options(self) -> None:
        """Missing output formats, zero frames, and malformed writer options fail validation."""

        figure = plt.figure()
        axes = figure.add_subplot(111, projection="3d")
        invalid_options = (
            ({"save_gif": False, "save_video": False}, "at least one"),
            ({"duration": 0.1, "frames_per_second": 1}, "rounded frame count"),
            ({"gif_writer_options": ("Quality",)}, "name/value"),
        )
        for options, token in invalid_options:
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, token):
                save_gif_video_3d_azimuth_rotation(figure, "unused", axes=axes, **options)

    def test_rotation_video_profile(self) -> None:
        """In the optional slow test group, require FFmpeg and decode the exported MPEG-4 frame."""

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
