"""MkDocs hook for the pywecsim documentation.

* Mounts the ported WEC-Sim applications (``examples/applications/**/README.md`` and their
  ``figures/*.png``) as pages under ``applications/`` and builds their navigation + gallery table.
* Mounts the tutorial notebooks (``examples/tutorials/*.ipynb``) through mkdocs-jupyter's
  ``notebook_dirs`` option when they exist (they are rendered as stored, never executed) and
  builds the tutorial index table.
* Shows the images in ``docs/assets/gallery/`` (if any) on the applications index.

Nothing here modifies files on disk: everything is generated at build time.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path, PurePosixPath

from mkdocs.plugins import event_priority
from mkdocs.structure.files import File

LOG = logging.getLogger("mkdocs.hooks.pywecsim_docs")

ROOT = Path(__file__).resolve().parents[2]
APPS = ROOT / "examples" / "applications"
TUTORIALS = ROOT / "examples" / "tutorials"
GALLERY = ROOT / "docs" / "assets" / "gallery"
GITHUB = "https://github.com/JesseRodriguez/pywecsim"

#: tutorial notebooks planned for examples/tutorials (shown as "coming soon" if missing)
PLANNED_TUTORIALS = {
    "01_quickstart_rm3": "Quick start: RM3 point absorber",
    "02_run_existing_wecsim_cases": "Run existing WEC-Sim cases unmodified",
    "03_bem_without_wamit": "BEM without WAMIT (Capytaine)",
    "04_power_matrix": "Power matrix",
    "05_control_strategies": "Control strategies",
    "06_moorings_and_visualization": "Moorings and visualisation",
    "07_extending_pywecsim": "Extending pywecsim with plugins",
}


def _slug(part: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", part).strip("-").lower()
    return s or "x"


# --------------------------------------------------------------------------------------------
# applications
# --------------------------------------------------------------------------------------------
class App:
    def __init__(self, readme: Path):
        self.readme = readme
        self.rel = readme.parent.relative_to(APPS)                  # e.g. Controls/Passive (P)
        self.slug = PurePosixPath(*[_slug(p) for p in self.rel.parts])
        # group pages (folders with sub-applications) are section indexes; leaves are plain pages
        # (a leaf named index.md would be swallowed as its parent's section index by Material)
        self.has_children = any(readme.parent.glob("*/README.md"))
        self.src_uri = (f"applications/{self.slug}/index.md" if self.has_children
                        else f"applications/{self.slug}.md")
        self.fig_prefix = "figures/" if self.has_children else f"{self.slug.name}/figures/"
        text = readme.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", text, re.M)
        self.title = m.group(1).strip() if m else str(self.rel)
        body = text[m.end():] if m else text
        paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        summary = ""
        for p in paras:
            if not p.startswith(("#", "|", "```", "*", "-")):
                summary = p
                break
        summary = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(summary.split()))
        if len(summary) > 220:
            summary = summary[:217].rsplit(" ", 1)[0] + " ..."
        self.summary = summary.replace("|", "\\|")
        figdir = readme.parent / "figures"
        self.figures = sorted(figdir.glob("*.png")) if figdir.is_dir() else []
        self.group = self.has_children

    @property
    def nav_title(self) -> str:
        return self.rel.parts[-1].replace("_", " ")

    @property
    def github(self) -> str:
        return f"{GITHUB}/tree/main/examples/applications/" + "/".join(
            p.replace(" ", "%20") for p in self.rel.parts)


def _apps() -> list[App]:
    if not APPS.is_dir():
        return []
    # the top-level examples/applications/README.md is the GitHub index page, not an application
    return [App(p) for p in sorted(APPS.rglob("README.md")) if p.parent != APPS]


def _app_nav(apps: list[App]):
    """Nested nav: top-level folder -> (optional intermediate folder) -> app pages."""
    tree: dict = {}
    for a in apps:
        node = tree
        for part in a.rel.parts[:-1]:
            node = node.setdefault(part, {})
        node.setdefault(a.rel.parts[-1], {})["__page__"] = a

    def build(name, node):
        page = node.get("__page__")
        children = [build(k, v) for k, v in sorted(node.items(), key=lambda kv: kv[0].lower())
                    if k != "__page__"]
        title = name.replace("_", " ")
        if not children:
            return {title: page.src_uri}
        items = ([page.src_uri] if page else []) + children
        return {title: items}

    return [build(k, v) for k, v in sorted(tree.items(), key=lambda kv: kv[0].lower())]


# --------------------------------------------------------------------------------------------
# tutorials
# --------------------------------------------------------------------------------------------
def _notebooks() -> list[Path]:
    if not TUTORIALS.is_dir():
        return []
    return sorted(p for p in TUTORIALS.glob("*.ipynb") if not p.name.startswith((".", "_")))


def _nb_title(path: Path) -> str:
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            if cell.get("cell_type") == "markdown":
                src = "".join(cell.get("source", []))
                m = re.search(r"^#\s+(.+)$", src, re.M)
                if m:
                    return m.group(1).strip()
                break
    except Exception:  # pragma: no cover - malformed notebook
        pass
    return PLANNED_TUTORIALS.get(path.stem, path.stem.replace("_", " "))


# --------------------------------------------------------------------------------------------
# MkDocs events
# --------------------------------------------------------------------------------------------
_STATE: dict = {}


def _find_nav_section(nav, title):
    for item in nav:
        if isinstance(item, dict) and title in item:
            return item
    return None


@event_priority(100)
def on_config(config):
    apps = _apps()
    _STATE["apps"] = apps
    nbs = _notebooks()
    _STATE["notebooks"] = nbs
    nav = config.get("nav") or []
    sec = _find_nav_section(nav, "Applications")
    if sec is not None:
        sec["Applications"] = ["applications/index.md"] + _app_nav(apps)
    sec = _find_nav_section(nav, "Tutorials")
    if sec is not None:
        sec["Tutorials"] = ["tutorials/index.md"] + [
            {_nb_title(p): f"tutorials/{p.name}"} for p in nbs]
    # mount the notebooks only if they exist (mkdocs-jupyter errors on a missing directory)
    jp = config["plugins"].get("mkdocs-jupyter")
    if jp is not None:
        dirs = dict(jp.config.get("notebook_dirs") or {})
        if nbs:
            dirs["tutorials"] = str(TUTORIALS)
        else:
            dirs.pop("tutorials", None)
        jp.config["notebook_dirs"] = dirs
    return config


@event_priority(100)
def on_files(files, config):
    for a in _STATE.get("apps", []):
        f = File.generated(config, a.src_uri, abs_src_path=str(a.readme))
        f.edit_uri = None
        files.append(f)
        for fig in a.figures:
            files.append(File.generated(config, f"applications/{a.slug}/figures/{fig.name}",
                                        abs_src_path=str(fig)))
    return files


_LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")


def _rewrite_app_links(markdown: str, app: App, by_dir: dict) -> str:
    """Relative links inside an application README -> generated page or GitHub source."""

    def sub(m):
        bang, text, target = m.groups()
        if re.match(r"^[a-z]+:|^#|^/", target):
            return m.group(0)
        path, _, frag = target.partition("#")
        resolved = (app.readme.parent / path).resolve()
        if resolved.name == "README.md" and resolved.parent in by_dir:
            other = by_dir[resolved.parent]
            rel = os.path.relpath(other.src_uri, os.path.dirname(app.src_uri))
            return f"{bang}[{text}]({rel}{'#' + frag if frag else ''})"
        if resolved.parent == app.readme.parent / "figures" and resolved.suffix == ".png":
            return f"{bang}[{text}]({app.fig_prefix}{resolved.name})"
        try:
            repo_rel = resolved.relative_to(ROOT)
        except ValueError:
            return f"`{text}`"
        kind = "tree" if resolved.is_dir() else "blob"
        url = f"{GITHUB}/{kind}/main/" + "/".join(p.replace(" ", "%20") for p in repo_rel.parts)
        return f"{bang}[{text}]({url})"

    return _LINK.sub(sub, markdown)


def _app_table() -> str:
    apps = [a for a in _STATE.get("apps", []) if not a.group]
    rows = ["| Application | What it shows | Figures |", "|---|---|:-:|"]
    for a in apps:
        name = " / ".join(p.replace("_", " ") for p in a.rel.parts)
        rows.append(f"| [{name}]({a.src_uri[len('applications/'):]}) | {a.summary} | {len(a.figures)} |")
    return f"**{len(apps)} ported applications.**\n\n" + "\n".join(rows)


def _gallery() -> str:
    imgs = sorted(p for p in GALLERY.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg", ".gif")) \
        if GALLERY.is_dir() else []
    if not imgs:
        return ""
    cells = "\n".join(
        f'<figure markdown="span">\n  ![{p.stem}](../assets/gallery/{p.name}){{ loading=lazy }}\n'
        f'  <figcaption>{p.stem.replace("_", " ")}</figcaption>\n</figure>' for p in imgs)
    return f'## Gallery\n\n<div class="pyw-gallery" markdown>\n{cells}\n</div>\n'


def _tutorial_table() -> str:
    nbs = {p.stem: p for p in _STATE.get("notebooks", [])}
    rows = ["| # | Tutorial | Notebook |", "|:-:|---|---|"]
    stems = list(PLANNED_TUTORIALS) + [s for s in nbs if s not in PLANNED_TUTORIALS]
    for i, stem in enumerate(stems, 1):
        if stem in nbs:
            title = _nb_title(nbs[stem])
            rows.append(f"| {i} | [{title}]({stem}.ipynb) | "
                        f"[`{stem}.ipynb`]({GITHUB}/blob/main/examples/tutorials/{stem}.ipynb) |")
        else:
            rows.append(f"| {i} | {PLANNED_TUTORIALS[stem]} | *coming soon* |")
    return "\n".join(rows)


def on_page_markdown(markdown, page, config, files):
    uri = page.file.src_uri
    if uri == "applications/index.md":
        markdown = markdown.replace("<!-- APPLICATIONS_TABLE -->", _app_table())
        markdown = markdown.replace("<!-- GALLERY -->", _gallery())
        return markdown
    if uri == "tutorials/index.md":
        return markdown.replace("<!-- TUTORIALS_TABLE -->", _tutorial_table())
    if uri.startswith("applications/"):
        apps = _STATE.get("apps", [])
        app = next((a for a in apps if a.src_uri == uri), None)
        if app is None:
            return markdown
        by_dir = {a.readme.parent.resolve(): a for a in apps}
        markdown = _rewrite_app_links(markdown, app, by_dir)
        page.edit_url = (f"{GITHUB}/edit/main/examples/applications/"
                         + "/".join(p.replace(" ", "%20") for p in app.rel.parts) + "/README.md")
        src = (f'\n\n!!! example "Source"\n    Run it with `python run.py` from '
               f'[`examples/applications/{app.rel.as_posix()}`]({app.github}) '
               f'(needs the reference data, see '
               f'[Installation]({"../" * len(PurePosixPath(app.src_uri).parent.parts)}getting-started/installation.md'
               f'#reference-data)).\n')
        m = re.search(r"^#\s+.+$", markdown, re.M)
        if m:
            markdown = markdown[:m.end()] + src + markdown[m.end():]
        if app.figures:
            cells = "\n".join(
                f'<figure markdown="span">\n  ![{f.stem}]({app.fig_prefix}{f.name}){{ loading=lazy }}\n'
                f'  <figcaption>{f.stem}</figcaption>\n</figure>' for f in app.figures)
            markdown += f'\n\n## Figures\n\n<div class="pyw-gallery" markdown>\n{cells}\n</div>\n'
        return markdown
    return markdown


def on_post_build(config):
    """Drop byte-code caches that the notebook-directory mount copies along with helper modules."""
    import shutil

    site = Path(config["site_dir"])
    for d in site.rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)
