# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select Qt's offscreen platform for every test of this component.

Pytest reads this file before it imports the test modules of this folder. The file belongs to the
component, so the setting also applies when the component tests run alone, for example in an
extracted source distribution (sdist). The offscreen platform draws into memory, so the tests open
no window on the desktop and need no display. Qt reads the setting once, when the first application
object starts, and that object lives until the process ends. Child processes that tests start
inherit the setting.
"""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"
