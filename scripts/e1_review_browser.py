"""Exercise the local HTML file in the NERSC system WebKitGTK browser under a private virtual display.

.. code-block:: bash

    python scripts/e1_review_browser.py E1_CBED_Crystal_Review.html tests/e1_review_controls.js
"""

from __future__ import annotations

import ctypes as ct
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def symbol(library: Any, name: str, result: Any, *arguments: Any) -> Any:
    """Declare a native GTK or WebKit function signature.

    .. code-block:: python

        title = symbol(webkit, "webkit_web_view_get_title", ct.c_char_p, ct.c_void_p)
    """
    fn = getattr(library, name)
    fn.argtypes, fn.restype = arguments, result
    return fn


def exercise(html: Path, tests: Path) -> str:
    """Load the offline artifact and run its control checks in a real web view.

    .. code-block:: python

        exercise(html_path, js_test)
    """
    ptr, char = ct.c_void_p, ct.c_char_p
    gtk, web = ct.CDLL("libgtk-3.so.0"), ct.CDLL("libwebkit2gtk-4.0.so.37")
    with subprocess.Popen(["Xvfb", "-displayfd", "1", "-screen", "0", "1280x900x24", "-nolisten", "tcp"],
                          stdout=subprocess.PIPE, text=True) as display:
        try:
            os.environ["DISPLAY"] = ":" + display.stdout.readline().strip()
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
            symbol(gtk, "gtk_init", None, ptr, ptr)(None, None)
            window = symbol(gtk, "gtk_window_new", ptr, ct.c_int)(0)
            view = symbol(web, "webkit_web_view_new", ptr)()
            symbol(gtk, "gtk_window_set_default_size", None, ptr, ct.c_int, ct.c_int)(window, 1280, 900)
            symbol(gtk, "gtk_container_add", None, ptr, ptr)(window, view)
            symbol(gtk, "gtk_widget_show_all", None, ptr)(window)
            symbol(web, "webkit_web_view_load_uri", None, ptr, char)(view, html.resolve().as_uri().encode())
            title = symbol(web, "webkit_web_view_get_title", char, ptr)
            pending = symbol(web, "webkit_web_view_is_loading", ct.c_int, ptr)
            iterate = symbol(gtk, "gtk_main_iteration_do", ct.c_int, ct.c_int)
            evaluate = symbol(web, "webkit_web_view_run_javascript", None, ptr, char, ptr, ptr, ptr)
            started, deadline = False, time.monotonic() + 50
            while time.monotonic() < deadline:
                iterate(0)
                status = (title(view) or b"").decode()
                if status.startswith("PASS-"):
                    return status
                if status.startswith("FAIL-"):
                    raise ValueError(status)
                if not started and status and not pending(view):
                    evaluate(view, tests.read_bytes(), None, None, None)
                    started = True
                time.sleep(.01)
            raise TimeoutError(f"WebKit control check timed out (title={status!r})")
        finally:
            display.terminate()


if __name__ == "__main__":
    print(exercise(Path(sys.argv[1]), Path(sys.argv[2])), flush=True)
