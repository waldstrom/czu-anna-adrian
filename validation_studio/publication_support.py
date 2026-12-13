"""Reusable, offline publication exports with explicit missing-data provenance."""
from __future__ import annotations

import base64
from copy import deepcopy
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


DEMO = "SYNTHETIC DEMONSTRATION / NOT STUDY EVIDENCE"
UNCERTAINTY = (
    "95% intervals resample animals' fixed out-of-fold predictions. They are conditional on "
    "the observed animals and fitted models, omit model-refitting uncertainty, and do not remove "
    "shared-herd or site dependence. The recorded number of sampled animals limits replication; "
    "a seven-animal study has particularly limited population-level information."
)
MISSING = "Blank cells and NA mean unavailable or undefined, never an imputed zero."
COLORS = ["#176d80", "#d57732", "#537d3c", "#8e65a8", "#b34c61", "#777c3b", "#3467a3", "#6b737d"]
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
         "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}


def read_json(path, fallback=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback


def read_csv(path):
    try:
        # Literal animal IDs such as 001 and NA must survive every export.
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


def numeric(frame, column):
    if column not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def display(value):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(clean(value), ensure_ascii=False)
    return str(value)


def latex_escape(value):
    lookup = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
              "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(lookup.get(c, c) for c in display(value))


def source_names(values):
    return [str(v.get("path", v.get("filename", v))) if isinstance(v, dict) else str(v) for v in values]


def reviewer_fields(values):
    numbers = [int(str(v)[1:]) if str(v).startswith("R") else int(v) for v in values]
    return {"reviewer_ids": [f"R{n:02}" for n in numbers], "reviewer_numbers": numbers}


CSS = """
:root{color-scheme:light;--ink:#142c36;--muted:#526670;--line:#d7e2e6;--accent:#176d80}
*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:var(--ink);font:16px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1240px;margin:auto;padding:40px 28px 80px}h1{font-size:38px;line-height:1.15;letter-spacing:-1px}h2{font-size:27px;margin-top:42px}
h3{font-size:20px}p{max-width:100ch}a{color:var(--accent)}header{border-top:7px solid var(--accent);padding:24px 0}
.kicker{font-weight:750;letter-spacing:2px;font-size:12px;text-transform:uppercase}.card{background:white;border:1px solid var(--line);border-radius:12px;padding:24px;margin:20px 0}
.banner{background:#fff1d8;border:2px solid #c7801d;padding:16px;font-weight:750;border-radius:8px}.note,.caption{color:var(--muted);font-size:14px}.pending{border-left:5px solid #c7801d}.badge{display:inline-block;background:#e3f0f2;border-radius:5px;padding:2px 8px;font-size:12px;font-weight:700}
.scroll{overflow:auto;max-height:720px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}th{background:#eaf1f3;position:sticky;top:0}tr:nth-child(even){background:#fafcfc}img{max-width:100%;height:auto}.links{font-size:13px}.links a{margin-right:14px}code{font-size:13px;background:#eef3f4;padding:2px 4px}nav{display:flex;flex-wrap:wrap;gap:12px}details summary{cursor:pointer;font-weight:650}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:15px}.metric{font-size:28px;font-weight:750}
@media print{body{background:white}main{max-width:none;padding:0}.card{break-inside:avoid;border:0}.scroll{max-height:none;overflow:visible}th{position:static}.links{display:none}details{display:block}}
"""


class PublicationBundle:
    """Build a new bundle transactionally; preserve a prior bundle on failure."""
    def __init__(self, artifacts_dir, prefix="publication", *, demo=False, kind="single_run", title=None):
        self.base = Path(artifacts_dir).resolve()
        self.base.mkdir(parents=True, exist_ok=True)
        self.prefix, self.demo = prefix, bool(demo)
        self.work = Path(tempfile.mkdtemp(prefix="." + prefix + "-", dir=self.base))
        (self.work / "figures").mkdir()
        (self.work / "tables").mkdir()
        self.pdf = PdfPages(self.work / "figure_atlas.pdf", metadata={"Title": title or "Reviewer publication figure atlas"})
        self.manifest = {"schema_version": 1, "kind": kind, "demo": self.demo,
            "title": title or "Red deer validation: reviewer figures and tables",
            "manifest_path": f"{prefix}/manifest.json", "report_html": f"{prefix}/report.html",
            "figure_atlas_pdf": f"{prefix}/figure_atlas.pdf", "atlas_pdf": f"{prefix}/figure_atlas.pdf",
            "figures": [], "tables": [], "reviewer_evidence": [], "limitations": [], "files": []}
        self.table_data = {}
        self.closed = False
        # A PDF must use the same font embedding mode for its cover and later
        # pages; mixing a default Type-3 cover with Type-42 captions corrupts
        # the shared font resource's text encoding in some PDF readers.
        with plt.rc_context(STYLE):
            self._cover()

    def _cover(self):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.10, .88, "REVIEWER OUTPUT ATLAS", fontsize=12, color=COLORS[0], weight="bold")
        fig.text(.10, .79, "\n".join(textwrap.wrap(self.manifest["title"], 32)), fontsize=25, weight="bold", va="top")
        note = (DEMO + "\n\n" if self.demo else "AUTHOR REVIEW COPY\n\n") + (
            "Figures and captions are generated from the recorded analysis artifacts. "
            "Missing author facts or source assets remain explicitly pending.\n\n" + UNCERTAINTY +
            "\n\nExact data tables accompany this atlas as CSV, HTML, Markdown and LaTeX. "
            "The self-contained report includes tables and a 32-comment evidence index.")
        fig.text(.10, .52, "\n".join(textwrap.fill(p, 75) for p in note.split("\n")), fontsize=11, va="top", linespacing=1.6)
        self._watermark(fig)
        self.pdf.savefig(fig)
        plt.close(fig)

    def _watermark(self, fig):
        if self.demo:
            fig.text(.5, .50, "SYNTHETIC DEMONSTRATION", ha="center", va="center", rotation=27,
                     fontsize=24, color="#9d5722", alpha=.18, zorder=1000)
            fig.text(.5, .018, DEMO, ha="center", fontsize=8, color="#8b4e15", weight="bold")

    def pending_figure(self, identifier, title, reason, *, reviewers=(), category="supplement", sources=()):
        if self.demo and DEMO not in reason:
            reason = DEMO + ". " + reason
        item = {"id": identifier, "title": title, "caption": reason, "status": "pending", "reason": reason,
                "category": category, **reviewer_fields(reviewers), "source_files": source_names(sources),
                "files": {}, "formats": {}, "data_tables": []}
        self.manifest["figures"].append(item)
        return item

    def figure(self, identifier, title, fig, caption, *, reviewers=(), category="supplement", sources=(), tables=()):
        if self.demo and DEMO not in caption:
            caption = DEMO + ". " + caption
        slug = identifier.replace(".", "_").replace(" ", "_")
        self._watermark(fig)
        fig.text(.012, .008 if not self.demo else .035, identifier, fontsize=8, color="#506670")
        files = {}
        for extension in ["png", "svg", "pdf"]:
            target = self.work / "figures" / f"{slug}.{extension}"
            fig.savefig(target, dpi=300, bbox_inches="tight")
            files[extension] = f"{self.prefix}/figures/{slug}.{extension}"
        self.pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        self._caption_page(identifier, title, caption, source_names(sources))
        item = {"id": identifier, "title": title, "caption": caption, "category": category,
            "status": "generated", "reason": None, **reviewer_fields(reviewers),
            "source_files": source_names(sources), "files": files, "formats": files, "data_tables": list(tables)}
        self.manifest["figures"].append(item)
        return item

    def _caption_page(self, identifier, title, caption, sources):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.09, .90, identifier, fontsize=14, weight="bold", color=COLORS[0])
        fig.text(.09, .84, textwrap.fill(title, 58), fontsize=17, weight="bold", va="top")
        body = caption + "\n\nSource artifacts: " + (", ".join(sources) or "Recorded configuration / explicitly pending author inputs")
        if self.demo:
            body = DEMO + "\n\n" + body
        fig.text(.09, .70, "\n\n".join(textwrap.fill(p, 85) for p in body.split("\n\n")),
                 fontsize=10.5, va="top", linespacing=1.65)
        self._watermark(fig)
        self.pdf.savefig(fig)
        plt.close(fig)

    def table(self, identifier, title, data, caption, *, reviewers=(), sources=(), status="generated", reason=None):
        if self.demo and DEMO not in caption:
            caption = DEMO + ". " + caption
        frame = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if frame.empty and not len(frame.columns):
            frame = pd.DataFrame([{"status": "pending", "reason": reason or "Source data are unavailable."}])
            status = "pending"
        for col in frame:
            frame[col] = frame[col].map(lambda v: json.dumps(clean(v), ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v)
        frame.insert(0, "evidence_status", "synthetic demonstration" if self.demo else "recorded study input / author verification required")
        self.table_data[identifier] = frame
        slug = identifier.replace(".", "_").replace(" ", "_")
        files = {ext: f"{self.prefix}/tables/{slug}.{ext}" for ext in ["csv", "md", "tex", "html"]}
        frame.to_csv(self.work / "tables" / f"{slug}.csv", index=False, na_rep="")
        heading = (DEMO + "\n\n" if self.demo else "") + title
        columns = [str(c) for c in frame.columns]
        md_escape = lambda v: display(v).replace("|", "\\|").replace("\n", " ")
        markdown = f"# {heading}\n\n{caption}\n\n{MISSING}\n\n| " + " | ".join(map(md_escape, columns)) + " |\n"
        markdown += "| " + " | ".join(["---"] * len(columns)) + " |\n"
        markdown += "\n".join("| " + " | ".join(md_escape(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)) + "\n"
        (self.work / "tables" / f"{slug}.md").write_text(markdown, encoding="utf-8")
        tex_frame = frame
        tex_note = ""
        if len(columns) > 9 or any(frame[c].map(lambda v: len(display(v))).max() > 120 for c in columns if len(frame)):
            tex_frame = pd.DataFrame([{"record": i+1, "field": col, "value": value} for i,row in enumerate(frame.itertuples(index=False, name=None)) for col,value in zip(columns,row)])
            tex_note = " Wide table exported in long form; the CSV preserves the original columns."
        tex_columns = list(tex_frame.columns)
        latex = "% Requires \\usepackage{longtable,booktabs}. Missing values are NA, never zero.\n\\begingroup\n\\small\n\\setlength{\\tabcolsep}{2pt}\n"
        widths = ("p{0.07\\linewidth}p{0.28\\linewidth}p{0.55\\linewidth}" if tex_note else "".join("p{"+f"{.90/len(tex_columns):.4f}"+"\\linewidth}" for _ in tex_columns))
        latex += "\\begin{longtable}{" + widths + "}\n\\caption{" + latex_escape(heading + ". " + caption + tex_note) + "}\\\\\n\\toprule\n"
        latex += " & ".join(map(latex_escape, tex_columns)) + " \\\\\n\\midrule\n\\endfirsthead\n"
        latex += " & ".join(map(latex_escape, tex_columns)) + " \\\\\n\\midrule\n\\endhead\n"
        latex += "\n".join(" & ".join(latex_escape(v) for v in row) + " \\\\" for row in tex_frame.itertuples(index=False, name=None))
        latex += "\n\\bottomrule\n\\end{longtable}\n\\endgroup\n"
        (self.work / "tables" / f"{slug}.tex").write_text(latex, encoding="utf-8")
        fragment = frame.head(500).to_html(index=False, escape=True, na_rep="NA", border=0)
        if len(frame)>500:fragment="<p>Preview: first 500 of "+str(len(frame))+" rows. The accompanying CSV, Markdown and LaTeX contain all table rows.</p>"+fragment
        body = (f'<div class="banner">{html.escape(DEMO)}</div>' if self.demo else "") + f"<h1>{html.escape(identifier + ': ' + title)}</h1><p>{html.escape(caption)}</p><p class='note'>{html.escape(MISSING)}</p><div class='scroll'>{fragment}</div>"
        (self.work / "tables" / f"{slug}.html").write_text(self._page(title, body), encoding="utf-8")
        item = {"id": identifier, "title": title, "caption": caption, "category": "table", "status": status,
            "reason": reason, **reviewer_fields(reviewers), "source_files": source_names(sources), "files": files,
            "formats": files, "rows": len(frame), "columns": list(frame.columns)}
        self.manifest["tables"].append(item)
        return item

    def adopt(self, manifest, relative_root):
        """Include an existing baseline pack without duplicating its data files.

        Individual vector files remain original. The combined atlas embeds their
        300-dpi PNG panels; captions explicitly retain the baseline provenance.
        """
        root = (self.base / relative_root).resolve()
        if not root.is_relative_to(self.base):
            raise ValueError("Baseline publication path must stay inside the campaign artifacts.")
        for group in ["figures", "tables"]:
            for original in manifest.get(group, []):
                if original.get("id") == "ST99":
                    continue
                item = deepcopy(original)
                files = {}
                for extension, path in item.get("files", {}).items():
                    target = (root / path).resolve()
                    if not target.is_relative_to(root):
                        raise ValueError("A baseline publication file escapes its scenario directory.")
                    if target.is_file():
                        files[extension] = target.relative_to(self.base).as_posix()
                item["files"] = files
                item["formats"] = files
                item["source_run"] = str(relative_root)
                item["source_files"] = [str(Path(relative_root) / name) if not str(name).startswith("validation_studio.") else name for name in item.get("source_files", [])]
                item.update(reviewer_fields(item.get("reviewer_ids", item.get("reviewer_numbers", []))))
                if item.get("status") == "generated" and (not files or (group == "figures" and not {"png", "svg", "pdf"}.issubset(files))):
                    item.update(status="pending", reason="The baseline publication files are incomplete.")
                if self.demo and DEMO not in item.get("caption", ""):
                    item["caption"] = DEMO + ". " + item.get("caption", "")
                self.manifest[group].append(item)
                if group == "tables":
                    self.table_data[item["id"]] = read_csv(self.base / files["csv"]) if "csv" in files else pd.DataFrame([{"status":"pending", "reason":item.get("reason")}])
                elif item.get("status") == "generated":
                    fig, ax = plt.subplots(figsize=(11.69, 8.27))
                    ax.imshow(plt.imread(self.base / files["png"])); ax.axis("off")
                    fig.tight_layout()
                    self.pdf.savefig(fig)
                    plt.close(fig)
                    self._caption_page(item["id"], item["title"], item["caption"] + " The combined atlas embeds the baseline's 300-dpi panel; its individual SVG/PDF downloads retain the vector original.", item.get("source_files", []))
                for path in files.values():
                    target = self.base / path
                    self.manifest["files"].append({"path":path, "size_bytes":target.stat().st_size, "sha256":sha(target)})

    def _artifact_path(self, relative):
        path = Path(relative)
        return self.work / path.relative_to(self.prefix) if path.parts and path.parts[0] == self.prefix else self.base / path

    @staticmethod
    def _page(title, body):
        return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + html.escape(title) + '</title><style>' + CSS + '</style></head><body><main>' + body + '</main></body></html>'

    def finish(self, *, introduction="", reviewer_notes=None):
        reviewer_notes = reviewer_notes or {}
        all_items = self.manifest["figures"] + self.manifest["tables"]
        mapping = []
        for number_ in range(1, 33):
            items = [i for i in all_items if number_ in i["reviewer_numbers"]]
            mapping.append({"reviewer_number": number_, "reviewer_id": f"R{number_:02}", "comment_id": f"M{number_:02}" if number_ <= 18 else f"m{number_-18:02}",
                "artifact_ids": [i["id"] for i in items], "generated_ids": [i["id"] for i in items if i["status"] == "generated"],
                "pending_ids": [i["id"] for i in items if i["status"] != "generated"], "decision": "pending author review",
                "remaining": reviewer_notes.get(number_, "Inspect evidence and update the actual manuscript. Generated outputs do not automatically close this reviewer comment.")})
        self.manifest["reviewer_evidence"] = mapping
        self.table("ST99", "All 32 reviewer comments: output evidence and remaining work", mapping,
                   "This index links generated evidence to comments; no reviewer decision is automatically accepted.", reviewers=range(1, 33))
        self.pdf.close()
        title = self.manifest["title"]
        body = '<header><div class="kicker">Publication preparation / reviewer evidence</div><h1>' + html.escape(title) + '</h1></header>'
        if self.demo:
            body += '<div class="banner">' + html.escape(DEMO) + '</div>'
        body += '<nav><a href="#figures">Figures</a><a href="#tables">Tables</a><a href="#limitations">Scope and limitations</a></nav>'
        body += '<div class="card"><p>' + html.escape(introduction) + '</p><p class="note">' + html.escape(UNCERTAINTY + " " + MISSING) + '</p></div>'
        body += '<h2 id="figures">Figures</h2>'
        for item in self.manifest["figures"]:
            body += '<section class="card ' + ('pending' if item['status'] != 'generated' else '') + '"><span class="badge">' + html.escape(item["id"] + " / " + item["status"]) + '</span><h3>' + html.escape(item["title"]) + '</h3>'
            if item["status"] == "generated":
                path = self._artifact_path(item["files"]["svg"])
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                body += '<img alt="' + html.escape(item["title"], quote=True) + '" src="data:image/svg+xml;base64,' + encoded + '">'
            body += '<p class="caption">' + html.escape(item["caption"]) + '</p>' + self._links(item) + '</section>'
        body += '<h2 id="tables">Tables</h2>'
        for item in self.manifest["tables"]:
            frame = self.table_data[item["id"]]
            body += '<section class="card" id="' + html.escape(item["id"]) + '"><span class="badge">' + html.escape(item["id"] + " / " + item["status"]) + '</span><h3>' + html.escape(item["title"]) + '</h3><p class="caption">' + html.escape(item["caption"]) + '</p>' + self._links(item)
            preview_note = '<p class="note">Preview shows first 500 rows; downloads contain every row.</p>' if len(frame)>500 else ''
            body += '<details' + (' open' if len(frame) < 15 else '') + '><summary>' + str(len(frame)) + ' rows / exact values</summary>'+preview_note+'<div class="scroll">' + frame.head(500).to_html(index=False, escape=True, na_rep="NA", border=0) + '</div></details></section>'
        body += '<h2 id="limitations">Scope and limitations</h2><div class="card"><ul>' + ''.join('<li>' + html.escape(str(x)) + '</li>' for x in self.manifest["limitations"]) + '</ul></div>'
        (self.work / "report.html").write_text(self._page(title, body), encoding="utf-8")
        for path in sorted(self.work.rglob("*")):
            if path.is_file():
                self.manifest["files"].append({"path": f"{self.prefix}/" + path.relative_to(self.work).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha(path)})
        (self.work / "manifest.json").write_text(json.dumps(clean(self.manifest), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        destination = self.base / self.prefix
        if destination.exists():
            shutil.rmtree(destination)
        self.work.replace(destination)
        self.closed = True
        return clean(self.manifest)

    def _links(self, item):
        return '<p class="links">' + ''.join('<a href="' + html.escape(os.path.relpath(self.base / path, self.base / self.prefix).replace('\\', '/'), quote=True) + '">' + ext.upper() + '</a>' for ext, path in item["files"].items()) + '</p>'

    def abort(self):
        if not self.closed:
            self.pdf.close()
            shutil.rmtree(self.work, ignore_errors=True)
            self.closed = True
