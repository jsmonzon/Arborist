"""Sphinx configuration for the Arborist documentation."""

import os

import arborist

project = "Arborist"
author = "Sebastian Monzon"
copyright = "2026, Sebastian Monzon"
release = arborist.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "myst_nb",
    "sphinx_copybutton",
]

exclude_patterns = ["_build", "**.ipynb_checkpoints"]

# Notebooks are shown with their saved outputs; nothing is executed on Read the Docs.
nb_execution_mode = "off"

# MyST: $...$ math, ::: fences, definition lists
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# API reference
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "show-inheritance": False}
autosummary_generate = False
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
# Arborist's own docstring sections (see the Contributing page)
napoleon_use_ivar = True  # attributes as fields, so properties are not documented twice
napoleon_custom_sections = [("Required Interface", "params_style")]
default_role = "literal"  # `name` in a docstring renders as code

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "networkx": ("https://networkx.org/documentation/stable", None),
    "h5py": ("https://docs.h5py.org/en/stable", None),
}

html_theme = "furo"
html_title = f"Arborist {release}"
html_static_path = ["_static"]
html_theme_options = {
    "source_repository": "https://github.com/jsmonzon/Arborist",
    "source_branch": "main",
    "source_directory": "docs/",
}
nitpicky = False


def _syntax_sections(app, what, name, obj, options, lines):
    """Render Arborist's ``Syntax`` docstring section (a heading followed
    by an indented usage example) as a literal block, before napoleon
    parses the docstring."""
    out, i = [], 0
    while i < len(lines):
        head = lines[i].strip()
        underlined = i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"}
        if head in ("Syntax", "Syntax:") and (underlined or head.endswith(":")):
            i += 2 if underlined else 1
            out += [".. rubric:: Syntax", "", "::", ""]
            while i < len(lines) and (not lines[i].strip() or lines[i].startswith((" ", "\t"))):
                out.append("    " + lines[i].strip() if lines[i].strip() else "")
                i += 1
            out.append("")
            continue
        out.append(lines[i])
        i += 1
    lines[:] = out


def _copy_tutorials(app):
    """The tutorials live in tutorial_notebooks/ at the repository root;
    copy them (with their saved outputs) into docs/tutorials/ for the build."""
    import glob
    import shutil

    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(here, "tutorials")
    os.makedirs(dest, exist_ok=True)
    for path in glob.glob(os.path.join(here, "..", "tutorial_notebooks", "*.ipynb")):
        shutil.copy(path, dest)


def _figures_from_tutorials(app):
    """The figures on the docs pages are outputs of the tutorial notebooks: the
    figure of a cell tagged `figure:<name>` is what a page shows as
    `_figures/<name>.png`. Unpacked for the build only and gitignored; no
    figure file is kept in the repository."""
    import base64
    import glob
    import json

    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(here, "_figures")
    os.makedirs(dest, exist_ok=True)
    for path in glob.glob(os.path.join(here, "..", "tutorial_notebooks", "*.ipynb")):
        with open(path, encoding="utf-8") as f:
            cells = json.load(f)["cells"]
        for cell in cells:
            names = [t.split(":", 1)[1] for t in cell["metadata"].get("tags", []) if t.startswith("figure:")]
            images = [out["data"]["image/png"] for out in cell.get("outputs", []) if "image/png" in out.get("data", {})]
            for name in names:
                with open(os.path.join(dest, f"{name}.png"), "wb") as f:
                    f.write(base64.b64decode(images[0]))


def setup(app):
    app.connect("builder-inited", _copy_tutorials)
    app.connect("builder-inited", _figures_from_tutorials)
    app.connect("autodoc-process-docstring", _syntax_sections, priority=400)
