"""Headless plotting contract tests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import writers

from designopt.plotting import (
    format_figure_text,
    plot_box,
    plot_surrogate_boundary,
    save_figure,
    save_gif_video_3d_azimuth_rotation,
    save_print_figure,
    set_figure_size,
)
from designopt.surrogates import PolynomialSurrogate


class PlottingTests(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_box_artist_and_save(self) -> None:
        figure, axes = plt.subplots()
        artists = plot_box(axes, np.array([[0.0, 0.0], [1.0, 2.0]]))
        self.assertEqual(len(artists), 1)
        with tempfile.TemporaryDirectory() as folder:
            created = save_figure(figure, Path(folder) / "box", formats=("png", "svg"))
            self.assertTrue(all(path.is_file() for path in created))

    def test_figure_activation_and_legend_filter_removed_artists(self) -> None:
        """Invalid graphics values fail and removed artists do not enter legends."""

        from designopt.plotting import activate_graphics_object, legend_valid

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
        x = np.linspace(-1, 1, 10)[:, None]
        model = PolynomialSurrogate(2).fit(x, x**2)
        _, axes = plt.subplots()
        artists = plot_surrogate_boundary(axes, model, 0.25)
        self.assertGreaterEqual(len(artists), 1)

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
                page_layout="bestfit",
                resolution=72,
            )
            self.assertEqual({path.suffix for path in created}, {".png", ".pdf"})
            self.assertTrue(all(path.is_file() for path in created))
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

    @unittest.skipUnless(writers.is_available("ffmpeg"), "FFmpeg is not installed")
    def test_rotation_video_profile(self) -> None:
        """Video-only export with the ``MPEG-4`` profile writes an ``.mp4`` file through FFmpeg."""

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


if __name__ == "__main__":
    unittest.main()
