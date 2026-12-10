#!/usr/bin/env python3
"""Build the offline, source-aware worksheet for the additional Word comments.

Run from any directory:
    python scripts/build_additional_review.py

The source JSON belongs to the documentary audit. Decisions are made in the
generated browser page, keyed by shared edit ID rather than duplicated comments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "validation_studio" / "additional_review_items.json"
DEFAULT_OUTPUT = ROOT / "validation_studio" / "static" / "additional-review.html"


def validate_payload(data: dict) -> None:
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("The additional-review source must be a schema_version=1 object.")
    for key in ["sources", "items", "proposed_edits"]:
        if not isinstance(data.get(key), list):
            raise ValueError(key + " must be a list.")
    edits = data["proposed_edits"]
    ids = [item.get("id") for item in edits]
    if len(ids) != len(set(ids)) or any(not isinstance(value, str) or not re.fullmatch(r"AD\d+", value) for value in ids):
        raise ValueError("Shared paragraph edits need unique AD identifiers.")
    for edit in edits:
        if not isinstance(edit.get("before"), str) or not isinstance(edit.get("after"), str):
            raise ValueError(edit["id"] + " needs exact before text and a draft after string.")
    comment_ids = [item.get("id") for item in data["items"]]
    if len(comment_ids) != len(set(comment_ids)):
        raise ValueError("Comment identifiers must be unique.")
    for item in data["items"]:
        references = item.get("editIds", [])
        if not isinstance(references, list) or any(value not in ids for value in references):
            raise ValueError(str(item.get("id")) + " references an unknown shared paragraph edit.")


def safe_json(value) -> str:
    """Keep source text inert even if it contains an HTML closing-script tag."""
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            .replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
            .replace("\u2028", r"\u2028").replace("\u2029", r"\u2029"))


def build_html(data: dict) -> str:
    validate_payload(data)
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    # Insert untrusted source content last; its text is never a template.
    return (HTML_TEMPLATE.replace("__SOURCE_FINGERPRINT__", fingerprint)
            .replace("__SEED_JSON__", safe_json({"schema_version": 1, "snapshot_id": "workspace", "decisions": {}}))
            .replace("__REVIEW_DATA__", safe_json(data)))


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>Additional comments · Red Deer Revision Review</title>
<style>
:root{--paper:#f4f5ed;--surface:#fffef9;--ink:#203c39;--muted:#647a70;--green:#286950;--dark:#174a39;--sage:#e7eedf;--line:#dce4d5;--cream:#fff4d8;--amber:#88621d;--red:#a04a41;--rose:#fff0e9;--radius:18px;font-family:Inter,"Segoe UI",Arial,sans-serif;color:var(--ink);font-size:15px;line-height:1.6}
*{box-sizing:border-box}body{margin:0;background:var(--paper)}button,input,select,textarea{font:inherit}button,a{touch-action:manipulation}button{cursor:pointer}a{color:var(--green);text-underline-offset:3px}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,summary:focus-visible{outline:3px solid #73a87c;outline-offset:3px}button:disabled{cursor:not-allowed;opacity:.55}h1,h2,h3,p{margin:0}h1{font-family:Georgia,"Times New Roman",serif;font-size:clamp(32px,4vw,51px);font-weight:400;line-height:1.13;letter-spacing:-.035em}h2{font-size:22px;line-height:1.3;letter-spacing:-.025em}h3{font-size:17px;line-height:1.4}p+p{margin-top:12px}code{font-size:12px;background:#edf2e7;border-radius:5px;padding:2px 5px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace;background:#f1f4eb;padding:14px;border-radius:10px;margin:12px 0;max-height:400px;overflow:auto}[hidden]{display:none!important}
.skip{position:fixed;left:12px;top:-60px;z-index:100;background:white;padding:10px}.skip:focus{top:12px}.shell{display:grid;grid-template-columns:258px minmax(0,1fr);min-height:100vh}.sidebar{position:sticky;top:0;height:100vh;display:flex;flex-direction:column;padding:30px 22px;background:#fbfcf5;border-right:1px solid var(--line);overflow:auto}.brand{display:flex;gap:12px;align-items:center;text-decoration:none;color:var(--ink);font-size:17px;font-weight:700;line-height:1.2;letter-spacing:-.035em}.brand-mark{width:42px;height:46px;padding:9px;background:#e4ecda;border-radius:12px;color:var(--green)}.brand small{display:block;font-size:9px;letter-spacing:.17em;margin-top:7px;text-transform:uppercase;color:var(--green)}.side-intro{margin:34px 0 20px;font-size:12px;color:var(--muted)}.eyebrow{display:block;font-size:10px;font-weight:750;letter-spacing:.15em;text-transform:uppercase;color:var(--green);margin-bottom:9px}.nav{display:flex;flex-direction:column;gap:6px}.nav button{display:flex;align-items:center;gap:10px;text-align:left;padding:12px 11px;border:1px solid transparent;background:transparent;border-radius:11px;color:var(--ink);font-size:12px;font-weight:650}.nav button:hover{background:#edf2e5}.nav button.active{background:var(--sage);border-color:#d8e3cc}.nav .number{height:27px;width:27px;border-radius:8px;border:1px solid var(--line);display:grid;place-items:center;font-size:10px;font-weight:500;flex:none}.nav .active .number{background:var(--green);color:white;border-color:var(--green)}.nav .count{margin-left:auto;font-size:10px;color:var(--muted)}.side-bottom{margin-top:auto;padding-top:30px;font-size:11px;color:var(--muted)}.side-bottom a{display:block;margin:11px 0}.progress-track{height:6px;border-radius:10px;background:#e0e8d7;overflow:hidden;margin:12px 0 7px}.progress-fill{height:100%;background:var(--green);width:0;transition:width .15s}.side-progress{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:20px 0}.save-indicator{display:flex;gap:7px;align-items:flex-start;margin-top:16px;font-size:10px}.save-dot{width:7px;height:7px;margin-top:5px;background:#69946c;border-radius:50%;flex:none}.main{min-width:0}.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;min-height:75px;padding:15px 42px;border-bottom:1px solid var(--line);background:#f8faf2;font-size:11px;color:var(--muted)}.topbar strong{color:var(--ink);font-weight:500}.topbar-actions{display:flex;gap:8px;flex-wrap:wrap}.button{display:inline-flex;align-items:center;justify-content:center;gap:7px;padding:10px 15px;min-height:40px;border:1px solid #c7d6bd;border-radius:9px;color:var(--ink);background:white;font-size:12px;font-weight:650;text-decoration:none}.button:hover{background:#f0f5e9;border-color:#a1bc96}.button.primary{background:var(--green);border-color:var(--green);color:#fff}.button.primary:hover{background:var(--dark)}.button.soft{background:#edf3e5;border-color:#d3e0c9;color:var(--green)}.button.small{font-size:11px;padding:7px 11px;min-height:32px}.button.text{background:transparent;border-color:transparent;color:var(--muted)}.button.danger{color:var(--red);background:#fff9f5;border-color:#e5c5ba}.content{max-width:1450px;margin:0 auto;padding:39px 42px 70px}.heading{display:flex;align-items:flex-start;justify-content:space-between;gap:30px;margin-bottom:29px}.lede{max-width:760px;color:var(--muted);font-size:14px;margin-top:15px;line-height:1.8}.round-badge{height:79px;width:79px;border-radius:50%;background:#e7eeda;border:1px solid #d5dfc7;display:grid;place-content:center;text-align:center;color:var(--green);flex:none;margin-top:12px}.round-badge strong{font-family:Georgia,serif;font-size:31px;font-weight:400;line-height:1}.round-badge span{font-size:8px;letter-spacing:.13em;text-transform:uppercase;margin-top:7px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:22px}.stat{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:19px 20px}.stat strong{display:block;font-family:Georgia,serif;font-weight:400;font-size:34px;color:var(--green);line-height:1.2}.stat span{display:block;color:var(--ink);font-size:11px;margin-top:5px}.stat small{display:block;color:var(--muted);font-size:10px;margin-top:5px}.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);padding:25px;box-shadow:0 4px 20px #233b1c06}.card+.card{margin-top:19px}.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(230px,1fr);gap:20px;align-items:start}.stack{display:flex;flex-direction:column;gap:18px}.stack .card+.card{margin-top:0}.card-title{display:flex;align-items:flex-start;justify-content:space-between;gap:15px;margin-bottom:15px}.muted{color:var(--muted)}.small{font-size:12px}.tiny{font-size:10px}.notice{display:flex;gap:12px;padding:17px 19px;border:1px solid #e6d7b6;border-radius:12px;background:var(--cream);color:#72551d;font-size:12px;margin:18px 0;line-height:1.7}.notice-mark{font-family:Georgia,serif;font-size:22px;line-height:1.3}.notice.green{background:#eef4e6;color:#3b6348;border-color:#d5e2c7}.notice.compact{margin:13px 0;padding:13px 15px}.navy{background:#244b3d;color:#f6faee;border-color:#244b3d}.navy .eyebrow{color:#bad2ad}.navy p{color:#d0decb}.navy h2{font-family:Georgia,serif;font-weight:400;font-size:28px}.check-list{list-style:none;padding:0;margin:15px 0 0}.check-list li{display:flex;gap:10px;padding:12px 0;border-top:1px solid #ffffff24;font-size:12px}.check-list li:before{content:"↗";color:#c6dcb8}.finding{padding:17px 0;border-top:1px solid var(--line)}.finding:first-child{padding-top:0;border-top:0}.finding h3{font-size:14px;margin-bottom:7px}.finding p{font-size:12px;color:var(--muted)}.pill{display:inline-flex;align-items:center;gap:5px;padding:4px 8px;border-radius:6px;background:#eaf0e2;color:#536c49;font-size:10px;font-weight:650;line-height:1.4;white-space:normal}.pill.pending{background:var(--cream);color:var(--amber)}.pill.accepted{background:#e5f1e3;color:#316a40}.pill.rejected{background:var(--rose);color:var(--red)}.pill.neutral{background:#eef1e9;color:#68796b}.pills{display:flex;align-items:center;gap:7px;flex-wrap:wrap}.toolbar{display:flex;gap:11px;align-items:end;flex-wrap:wrap;margin:24px 0 18px}.field{display:flex;flex-direction:column;gap:6px;min-width:150px}.field.grow{flex:1}.field label{font-size:11px;font-weight:650}.field input,.field select{border:1px solid #cfdcc6;border-radius:9px;background:#fffefb;padding:11px 12px;min-height:44px;width:100%;color:var(--ink)}.results-note{font-size:11px;color:var(--muted);margin-bottom:15px}.comment{background:var(--surface);border:1px solid var(--line);border-radius:15px;overflow:hidden;margin-bottom:13px}.comment>summary{display:flex;align-items:flex-start;gap:15px;list-style:none;padding:21px;cursor:pointer}.comment>summary::-webkit-details-marker{display:none}.comment>summary:after{content:"+";margin-left:auto;font-size:22px;color:var(--green);font-weight:400;line-height:1}.comment[open]>summary:after{content:"−"}.comment-id{height:38px;min-width:43px;display:grid;place-items:center;background:#eaf0df;border-radius:9px;font-size:11px;color:var(--green);font-weight:700}.comment-head{min-width:0}.comment h3{font-size:15px;line-height:1.45}.comment-summary{margin-top:7px;color:var(--muted);font-size:12px;line-height:1.65;max-width:920px}.comment .pills{margin-top:10px}.comment-body{padding:0 23px 24px 80px}.label{display:block;font-size:10px;font-weight:750;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);margin-bottom:9px}.quoted{margin:0;padding:15px 17px;border-left:3px solid #b4c8a4;background:#f2f5eb;color:#425c48;white-space:pre-wrap;font-size:13px;line-height:1.8;overflow-wrap:anywhere}.comment .quoted+.label{margin-top:20px}.comment-actions{display:flex;gap:8px;flex-wrap:wrap;margin-top:18px}.details{margin-top:14px;font-size:12px}.details>summary{cursor:pointer;color:var(--green);font-weight:600}.source-location{font-size:11px;color:var(--muted);margin-top:12px;overflow-wrap:anywhere}.source-location strong{color:var(--ink)}.source-location code{font-size:10px}.exact-text{white-space:pre-wrap;overflow-wrap:anywhere}.edit-card{background:#fffef9;border:1px solid var(--line);border-radius:18px;overflow:hidden;margin-bottom:23px;scroll-margin-top:20px}.edit-card[data-decision="accepted"]{border-color:#a9c69c}.edit-card[data-decision="rejected"]{border-color:#dfbbb2}.edit-heading{padding:23px 25px 0;display:flex;align-items:flex-start;justify-content:space-between;gap:20px}.edit-title .eyebrow{margin-bottom:7px}.edit-title h3{font-size:18px}.edit-title p{font-size:12px;color:var(--muted);margin-top:8px}.edit-intro{padding:17px 25px 0;font-size:12px;color:var(--muted)}.edit-intro details{margin-top:14px}.prerequisites{padding:0 25px}.prerequisites ul{padding-left:18px;margin:7px 0 0}.diff-grid{display:grid;grid-template-columns:1fr 1fr;gap:0;margin-top:21px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}.diff-panel{padding:22px 24px;min-width:0}.diff-panel.before{background:#f5f3eb;border-right:1px solid var(--line)}.diff-panel.after{background:#f7faf1}.diff-label{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:10px;font-weight:750;text-transform:uppercase;letter-spacing:.09em;margin-bottom:15px}.diff-label span:last-child{font-weight:400;font-size:9px;letter-spacing:0;text-transform:none;color:var(--muted)}.before-text{font-size:13px;line-height:1.9;color:#60705d;white-space:pre-wrap;overflow-wrap:anywhere}.after-text{display:block;width:100%;min-height:220px;resize:vertical;border:1px solid #d6e2ca;border-radius:9px;background:#fffefb;padding:13px 14px;color:#244c39;line-height:1.85;font-size:13px;overflow-wrap:anywhere}.edit-footer{padding:19px 24px 23px}.decision-row{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}.decision-buttons{display:flex;gap:7px;flex-wrap:wrap}.decision-buttons [aria-pressed="true"]{box-shadow:0 0 0 2px #71955c66}.edit-notes{display:block;width:100%;min-height:69px;resize:vertical;border:1px solid #d6dfcf;background:#fffefb;border-radius:8px;padding:11px 13px;font-size:12px;color:var(--ink);margin-top:8px}.notes-label{display:block;margin-top:18px;font-size:11px;font-weight:650}.draft-hint{font-size:10px;color:var(--muted);margin-top:10px}.edit-card:target{box-shadow:0 0 0 3px #9ab88966}.source-card{margin-bottom:15px}.source-card h3{overflow-wrap:anywhere}.data-list{margin:13px 0 0;display:grid;grid-template-columns:minmax(110px,170px) minmax(0,1fr);gap:8px 16px;font-size:12px}.data-list dt{color:var(--muted);overflow-wrap:anywhere}.data-list dd{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.source-hash{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:10px;overflow-wrap:anywhere;color:#6c7c62;margin-top:10px}.export-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:17px}.export-card{display:flex;flex-direction:column;gap:15px;min-height:225px}.export-card p{font-size:12px;color:var(--muted)}.export-card .button{margin-top:auto;align-self:flex-start}.file-input{width:100%;font-size:12px;padding:12px;border:1px dashed #adbf9e;border-radius:10px;background:#f5f8ed}.empty{padding:40px;text-align:center;background:#fffef8;border:1px dashed #cbd9bf;border-radius:14px;color:var(--muted)}.toast{position:fixed;left:50%;bottom:25px;transform:translateX(-50%);background:#224b3a;color:#fffaf1;padding:13px 19px;border-radius:11px;box-shadow:0 5px 30px #1e342c26;max-width:min(650px,calc(100vw - 32px));font-size:12px;z-index:30}.toast.error{background:#8c4439}.footer{margin-top:30px;padding-top:20px;border-top:1px solid var(--line);font-size:10px;color:var(--muted);display:flex;justify-content:space-between;gap:15px;flex-wrap:wrap}.mini-table{width:100%;border-collapse:collapse;font-size:11px}.mini-table th,.mini-table td{text-align:left;padding:11px 9px;border-bottom:1px solid var(--line);vertical-align:top}.mini-table th{font-size:10px;color:var(--muted);font-weight:600}.mini-table code{font-size:10px}.mobile-brand{display:none}.divider{height:1px;background:var(--line);margin:22px 0}
.content:focus{outline:none}
@media(max-width:1150px){.shell{grid-template-columns:225px minmax(0,1fr)}.sidebar{padding:26px 17px}.content{padding:30px 27px 55px}.topbar{padding:14px 27px}.grid{grid-template-columns:1fr}.export-grid{grid-template-columns:1fr}.export-card{min-height:0}.stats{gap:10px}.stat{padding:16px}.stat strong{font-size:29px}.diff-panel{padding:19px}.edit-heading{padding:21px 21px 0}.edit-intro,.prerequisites{padding-left:21px;padding-right:21px}.round-badge{height:69px;width:69px}}
@media(max-width:790px){.shell{display:block}.sidebar{position:static;height:auto;padding:18px 19px;border-right:0;border-bottom:1px solid var(--line);overflow:visible}.sidebar .brand{font-size:16px}.side-intro,.side-bottom{display:none}.nav{display:flex;flex-direction:row;gap:5px;overflow-x:auto;margin-top:18px;padding-bottom:2px}.nav button{white-space:nowrap;padding:9px 10px;font-size:10px;gap:7px}.nav .number{display:none}.nav .count{font-size:9px}.topbar{padding:12px 19px;min-height:60px;gap:10px}.topbar>span{font-size:10px}.topbar-actions{gap:5px}.topbar .button{padding:7px 9px;min-height:32px;font-size:10px}.content{padding:27px 19px 40px}.heading{gap:15px;margin-bottom:24px}h1{font-size:37px}.lede{font-size:13px;line-height:1.75}.round-badge{display:none}.stats{grid-template-columns:1fr 1fr;gap:10px}.stat{padding:16px 18px}.stat strong{font-size:31px}.card{padding:21px}.notice{font-size:11px;padding:14px 16px}.comment>summary{padding:17px;gap:12px}.comment-id{height:33px;min-width:37px;font-size:10px}.comment h3{font-size:14px}.comment-summary{font-size:11px}.comment-body{padding:0 18px 20px}.comment .quoted{font-size:12px}.toolbar{margin-top:22px}.field{min-width:130px}.field.grow{flex-basis:100%}.field input,.field select{font-size:16px}.edit-heading{padding:20px 18px 0;gap:13px}.edit-title h3{font-size:17px}.edit-intro,.prerequisites{padding-left:18px;padding-right:18px}.diff-grid{grid-template-columns:1fr}.diff-panel.before{border-right:0;border-bottom:1px solid var(--line)}.diff-panel{padding:19px 18px}.before-text{font-size:12px}.after-text,.edit-notes{font-size:16px;line-height:1.7}.after-text{min-height:230px}.edit-footer{padding:18px}.decision-buttons{gap:6px}.decision-buttons .button{font-size:11px;padding:9px 11px}.data-list{grid-template-columns:1fr;gap:3px}.data-list dd{margin-bottom:10px}.export-grid{gap:13px}.mini-table{font-size:10px}.mini-table td,.mini-table th{padding:9px 5px}.footer{font-size:9px}}
@media print{.sidebar,.topbar,.toolbar,.button,.toast,.footer,#exports,.draft-hint{display:none!important}.shell{display:block}.content{max-width:none;padding:0}body{background:white}.view{display:block!important}.card,.edit-card,.comment{break-inside:avoid;box-shadow:none;border-color:#bbb}.diff-grid{grid-template-columns:1fr 1fr}.after-text,.edit-notes{border:0;resize:none;height:auto;color:#000}.comment-body{display:block}.comment{margin-bottom:14px}.quoted{background:white}.stats{grid-template-columns:repeat(4,1fr)}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<a class="skip" href="#main">Skip to the review</a>
<div class="shell">
<aside class="sidebar">
<a class="brand" href="index.html"><svg class="brand-mark" viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M13 14 7 8 8 2M8 9 2 7M19 14 25 8 24 2M24 9 30 7M11 14 13 23 16 28 19 23 21 14 16 11Z"/><path d="m13 18 1 1m5-1-1 1M14 24h4"/></svg><span>Red Deer<small>Revision workspace</small></span></a>
<p class="side-intro"><span class="eyebrow">Additional Word review</span>Trace each comment to its source. Make one decision for each shared paragraph.</p>
<nav class="nav" aria-label="Review sections">
<button type="button" data-view="overview" class="active"><span class="number">01</span>Overview</button>
<button type="button" data-view="comments"><span class="number">02</span>Point by point<span class="count" id="nav-comment-count"></span></button>
<button type="button" data-view="paragraphs"><span class="number">03</span>Paragraph decisions<span class="count" id="nav-edit-count"></span></button>
<button type="button" data-view="sources"><span class="number">04</span>Source evidence</button>
<button type="button" data-view="exports"><span class="number">05</span>Save &amp; export</button>
</nav>
<div class="side-bottom">
<div class="side-progress"><strong id="decision-progress">0 paragraphs decided</strong><div class="progress-track" role="progressbar" aria-label="Paragraph decisions" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><div class="progress-fill" id="progress-fill"></div></div><span id="progress-detail">Your decisions stay separate from validation results.</span></div>
<div class="save-indicator"><span class="save-dot"></span><span id="save-state">Changes stay in this browser. Export a copy to keep or share them.</span></div>
<a href="revision-review.html">Original 32-comment worksheet ↗</a><a href="index.html">Open Validation Studio ↗</a>
</div>
</aside>
<div class="main">
<header class="topbar"><span>Manuscript revision <span aria-hidden="true"> / </span><strong id="view-name">Additional comments</strong></span><div class="topbar-actions"><button class="button small" type="button" data-action="export-json">Save decisions</button><button class="button primary small" type="button" data-action="export-html">Download reviewed HTML</button></div></header>
<main class="content" id="main" tabindex="-1">
<section class="view" id="overview" aria-labelledby="overview-title">
<div class="heading"><div><span class="eyebrow">From reviewer comments to clear decisions</span><h1 id="overview-title">Read the finding.<br>Review the wording.<br>Decide once.</h1><p class="lede">An easy, source-linked overview of the additional Word comments and author replies. Compare exact original text with proposed paragraphs, edit the draft, and accept or reject the wording.</p></div><div class="round-badge"><strong id="total-records">58</strong><span>Review records</span></div></div>
<div class="stats" id="summary-stats"></div>
<div class="notice"><span class="notice-mark" aria-hidden="true">!</span><div><strong>Accepting wording is an editorial decision.</strong> It does not complete an analysis, verify a result, or resolve the reviewer’s concern. Prospective drafts and missing author facts remain explicitly marked.</div></div>
<div class="grid"><div class="card"><div class="card-title"><div><span class="eyebrow">What needs your attention</span><h2>Findings that change the revision</h2></div><span class="pill neutral">Source checked</span></div><div id="key-findings"></div></div><div class="stack"><div class="card navy"><span class="eyebrow">A single paragraph, one decision</span><h2>Shared edits stay in sync.</h2><p class="small" style="margin-top:14px">Several comments can point to the same replacement paragraph. Your choice follows its shared AD identifier, so competing copies cannot be accepted separately.</p><ul class="check-list"><li>Exact source comment and paragraph locator</li><li>Before / after text with editable drafts</li><li>Accept, reject or keep pending</li><li>Export a complete review with your notes</li></ul><button class="button soft" type="button" data-go="paragraphs" style="margin-top:20px">Review the paragraphs →</button></div><div class="card"><h3>Keep the two review rounds together</h3><p class="small muted" style="margin-top:10px">This page covers the newly supplied Word comments. Links to R01–R32 connect them to the original editorial review; decisions here use a separate record.</p><a class="button small" style="margin-top:16px" href="revision-review.html">Original review worksheet ↗</a></div></div></div>
<div class="card" style="margin-top:22px"><div class="card-title"><div><span class="eyebrow">Your revision so far</span><h2>Paragraph decisions</h2></div><button class="button small" type="button" data-go="paragraphs">Open all paragraphs →</button></div><div id="decision-summary"></div></div>
</section>
<section class="view" id="comments" hidden aria-labelledby="comments-title">
<div class="heading"><div><span class="eyebrow">One comment at a time</span><h1 id="comments-title">The easy point-by-point review</h1><p class="lede">Start with the short explanation. Open a comment for the original wording, exact source anchor, related editorial points, and its shared paragraph decisions.</p></div></div>
<div class="toolbar"><div class="field grow"><label for="comment-search">Search comments, anchors or editorial IDs</label><input id="comment-search" type="search" placeholder="Try smoothing, VeDBA, LOOCV, Optuna or R07"></div><div class="field"><label for="comment-filter">Paragraph decision</label><select id="comment-filter"><option value="all">All comments</option><option value="pending">Has pending wording</option><option value="accepted">Has accepted wording</option><option value="rejected">Has rejected wording</option><option value="none">No linked draft</option></select></div></div>
<p class="results-note" id="comment-result-count"></p><div id="comment-list"></div>
</section>
<section class="view" id="paragraphs" hidden aria-labelledby="paragraphs-title">
<div class="heading"><div><span class="eyebrow">Exact before / editable after</span><h1 id="paragraphs-title">Make the wording yours.</h1><p class="lede">Each AD identifier is one shared editorial decision. Check the prerequisites, refine the replacement paragraph, then accept, reject or leave it pending.</p></div></div>
<div class="notice compact"><span class="notice-mark" aria-hidden="true">!</span><div>Drafts that describe future analyses are proposals. Accepting them does not turn them into completed methods or study results. Editing decided wording returns that paragraph to <strong>Pending</strong>.</div></div>
<div class="toolbar"><div class="field grow"><label for="edit-search">Search paragraphs, sections or linked comments</label><input id="edit-search" type="search" placeholder="Search draft paragraphs"></div><div class="field"><label for="edit-filter">Show decisions</label><select id="edit-filter"><option value="all">All paragraphs</option><option value="pending">Pending</option><option value="accepted">Accepted wording</option><option value="rejected">Rejected wording</option><option value="custom">Edited drafts</option></select></div></div>
<p class="results-note" id="edit-result-count"></p><div id="edit-list"></div>
</section>
<section class="view" id="sources" hidden aria-labelledby="sources-title">
<div class="heading"><div><span class="eyebrow">Keep the evidence visible</span><h1 id="sources-title">The source record</h1><p class="lede">Document fingerprints, exact Word locators, author reply notes, tracked changes and supplementary-table findings. These records distinguish what the files show from what still needs to be done.</p></div></div>
<div id="source-list"></div><div class="divider"></div><div class="card"><h2>Author replies</h2><p class="small muted" style="margin:10px 0 20px">These are source-recorded reply notes. A proposed response or promise is not evidence that the requested analysis was completed.</p><div id="reply-list"></div></div>
<div class="card"><h2>Supplementary findings</h2><div id="supplement-list" style="margin-top:18px"></div></div>
<div class="card"><h2>Tracked changes</h2><p class="small muted" id="tracked-note" style="margin-top:10px"></p><div id="tracked-list" style="margin-top:18px"></div></div>
</section>
<section class="view" id="exports" hidden aria-labelledby="exports-title">
<div class="heading"><div><span class="eyebrow">A review you can keep and share</span><h1 id="exports-title">Save your decisions.</h1><p class="lede">Browser storage is convenient while you work. Download a copy for a durable record, a co-author, or the next editing session. Every export retains the source version.</p></div></div>
<div class="export-grid"><div class="card export-card"><span class="eyebrow">Continue the review</span><h2>Decisions JSON</h2><p>Every shared edit’s status, current wording and notes. Import it into this same source version to resume.</p><button class="button primary" type="button" data-action="export-json">Download decisions</button></div><div class="card export-card"><span class="eyebrow">Work in the manuscript</span><h2>Paragraphs &amp; notes</h2><p>Accepted paragraphs, edited drafts still pending, and a full decision log in Markdown. Prerequisites travel with each draft.</p><button class="button" type="button" data-action="export-markdown">Download Markdown</button></div><div class="card export-card"><span class="eyebrow">Share the complete context</span><h2>Reviewed HTML</h2><p>This entire offline worksheet with your current decisions embedded. It opens without a server or internet connection.</p><button class="button" type="button" data-action="export-html">Download reviewed page</button></div></div>
<div class="card" style="margin-top:24px"><h2>Restore a saved review</h2><p class="small muted" style="margin:12px 0 16px">Importing replaces this page’s current decisions. Files must belong to this exact source version; unrelated or older paragraph sets are rejected. You can undo the most recent import.</p><label class="label" for="import-file">Decisions JSON file</label><input class="file-input" id="import-file" type="file" accept=".json,application/json"><button class="button small" id="undo-import" type="button" hidden style="margin-top:13px">Undo last import</button><p class="small muted" id="import-status" role="status" style="margin-top:12px"></p></div>
<div class="card"><h2>Source version</h2><p class="small muted" style="margin-top:10px">This fingerprint identifies the embedded review data. It does not change when you edit paragraphs or decisions.</p><p class="source-hash" id="source-fingerprint"></p><p class="small muted" style="margin-top:15px">No manuscript file is changed by this worksheet. Accepted text still needs author review and incorporation into the manuscript.</p></div>
</section>
<footer class="footer"><span>Red Deer Revision Workspace · Additional Word review</span><span>Local editorial decisions · No automatic reviewer acceptance</span></footer>
</main>
</div></div>
<div class="toast" id="toast" role="status" aria-live="polite" hidden></div>
<noscript><p style="padding:30px">Enable JavaScript to use the source-linked decision worksheet. The complete review data remain embedded in this HTML file.</p></noscript>
<script id="review-data" type="application/json">__REVIEW_DATA__</script>
<script id="review-seed" type="application/json">__SEED_JSON__</script>
<script id="review-app">
(function () {
"use strict";
var DATA = JSON.parse(document.getElementById("review-data").textContent);
var SEED = JSON.parse(document.getElementById("review-seed").textContent);
var FINGERPRINT = "__SOURCE_FINGERPRINT__";
var EDITS = DATA.proposed_edits || [], COMMENTS = DATA.items || [];
var EDIT_MAP = new Map(EDITS.map(function (item) { return [item.id, item]; }));
var COMMENT_MAP = new Map(COMMENTS.map(function (item) { return [item.id, item]; }));
var SNAPSHOT_ID = typeof SEED.snapshot_id === "string" ? SEED.snapshot_id : "workspace";
var STORAGE_KEY = "red-deer-additional-review-v1:" + FINGERPRINT + ":" + SNAPSHOT_ID;
var currentView = "overview", decisions = Object.create(null), lastImport = null, saveOK = true, toastTimer = null;
function el(tag, className, text) { var element = document.createElement(tag); if (className) element.className = className; if (text !== undefined && text !== null) element.textContent = String(text); return element; }
function byId(id) { return document.getElementById(id); }
function list(value) { return Array.isArray(value) ? value : value === null || value === undefined || value === "" ? [] : [value]; }
function words(value) { return String(value === undefined || value === null ? "" : value).replace(/_/g, " "); }
function readable(value) { if (value === null || value === undefined) return "Not supplied"; if (typeof value === "string") return value; if (Array.isArray(value) && value.every(function (v) { return typeof v !== "object"; })) return value.join("; "); return JSON.stringify(value, null, 2); }
function pick(object, keys, fallback) { for (var i = 0; i < keys.length; i++) { if (object && object[keys[i]] !== undefined && object[keys[i]] !== null && object[keys[i]] !== "") return object[keys[i]]; } return fallback || ""; }
function pill(text, status) { return el("span", "pill " + (status || "neutral"), text); }
function decision(id) { return decisions[id]; }
function isCustom(id) { return decision(id).after !== EDIT_MAP.get(id).after; }
function linkedComments(id) { return COMMENTS.filter(function (item) { return (item.editIds || []).indexOf(id) >= 0; }); }
function initialDecisions() { var value = Object.create(null); EDITS.forEach(function (item) { value[item.id] = {status:"pending", after:item.after, notes:"", updated_at:null}; }); return value; }
function validatedDecisions(input) {
  if (!input || typeof input !== "object" || Array.isArray(input)) throw new Error("The decisions record must be an object.");
  var value = initialDecisions();
  Object.keys(input).forEach(function (id) {
    if (!EDIT_MAP.has(id)) throw new Error("Unknown shared paragraph identifier: " + id);
    var item = input[id];
    if (!item || typeof item !== "object" || ["pending","accepted","rejected"].indexOf(item.status) < 0 || typeof item.after !== "string" || typeof item.notes !== "string") throw new Error("Invalid decision fields for " + id + ".");
    if (item.after.length > 250000 || item.notes.length > 100000) throw new Error("The text for " + id + " exceeds the review import limit.");
    value[id] = {status:item.status, after:item.after, notes:item.notes, updated_at:typeof item.updated_at === "string" ? item.updated_at : null};
  });
  return value;
}
decisions = initialDecisions();
try { if (SEED.decisions && Object.keys(SEED.decisions).length) decisions = validatedDecisions(SEED.decisions); } catch (error) { byId("save-state").textContent = "The embedded decision snapshot was invalid; source drafts are shown."; }
try {
  var saved = localStorage.getItem(STORAGE_KEY);
  if (saved) { var stored = JSON.parse(saved); if (stored.source_fingerprint === FINGERPRINT) decisions = validatedDecisions(stored.decisions); }
} catch (error) { saveOK = false; }
function envelope() { return {schema_version:1, review_kind:"additional-word-review", source_fingerprint:FINGERPRINT, exported_at:new Date().toISOString(), snapshot_id:SNAPSHOT_ID, editorial_only:true, decisions:JSON.parse(JSON.stringify(decisions)), sources:DATA.sources, note:"Accepted wording is an editorial choice, not evidence of completed validation or accepted reviewer concerns."}; }
function persist() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(envelope())); saveOK = true; } catch (error) { saveOK = false; } refreshSave(); }
function refreshSave() { byId("save-state").textContent = saveOK ? "Saved in this browser. Export a copy to keep or share it." : "Changes are in memory. Browser saving is unavailable; export a copy before closing."; }
function toast(message, error) { var target = byId("toast"); target.textContent = message; target.className = "toast" + (error ? " error" : ""); target.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(function () { target.hidden = true; }, error ? 7000 : 3500); }
function counts() { var output = {pending:0, accepted:0, rejected:0, custom:0}; EDITS.forEach(function (item) { output[decision(item.id).status]++; if (isCustom(item.id)) output.custom++; }); return output; }
function button(text, className, callback) { var item = el("button", className || "button", text); item.type = "button"; item.addEventListener("click", callback); return item; }
function navigate(view, focusMain) {
  if (!byId(view) || !byId(view).classList.contains("view")) return;
  currentView = view;
  document.querySelectorAll(".view").forEach(function (section) { section.hidden = section.id !== view; });
  document.querySelectorAll("[data-view]").forEach(function (item) { item.classList.toggle("active", item.dataset.view === view); item.setAttribute("aria-current", item.dataset.view === view ? "page" : "false"); });
  byId("view-name").textContent = {overview:"Additional comments",comments:"Point-by-point review",paragraphs:"Shared paragraph decisions",sources:"Source evidence",exports:"Save and export"}[view];
  if (view === "comments") renderComments();
  if (view === "paragraphs") renderEdits();
  if (focusMain !== false) { byId("main").focus({preventScroll:true}); window.scrollTo({top:0,behavior:"auto"}); }
}
function jumpEdit(id) {
  byId("edit-search").value = ""; byId("edit-filter").value = "all";
  navigate("paragraphs", false);
  var target = byId("edit-" + id);
  if (target) { target.scrollIntoView({block:"start",behavior:"auto"}); target.querySelector(".after-text").focus({preventScroll:true}); }
}
function jumpComment(id) {
  byId("comment-search").value = id; byId("comment-filter").value = "all"; navigate("comments", false);
  var target = byId("comment-" + id); if (target) { target.open = true; target.scrollIntoView({block:"start",behavior:"auto"}); }
}
function updateSummary() {
  var value = counts(), done = value.accepted + value.rejected;
  byId("decision-progress").textContent = done + " of " + EDITS.length + " paragraphs decided";
  byId("progress-detail").textContent = value.accepted + " accepted · " + value.rejected + " rejected · " + value.pending + " pending";
  var percent = EDITS.length ? Math.round(done / EDITS.length * 100) : 0;
  byId("progress-fill").style.width = percent + "%"; document.querySelector(".progress-track").setAttribute("aria-valuenow", String(percent));
  var box = byId("decision-summary"); box.replaceChildren();
  var row = el("div", "pills"); row.append(pill(value.accepted + " accepted wording","accepted"),pill(value.rejected + " rejected wording","rejected"),pill(value.pending + " pending","pending"),pill(value.custom + " edited drafts","neutral")); box.append(row);
  var description = el("p","small muted","Decisions count shared paragraphs, not comments. Several comments may use the same draft."); description.style.marginTop="14px"; box.append(description);
  refreshSave();
}
function setStatus(id, status) { var record = decision(id); if (status === "accepted" && !record.after.trim()) { toast("Add replacement wording before accepting this paragraph.",true); return; } record.status = status; record.updated_at = new Date().toISOString(); persist(); updateSummary(); refreshEditCard(id); }
function refreshEditCard(id) {
  var card = byId("edit-" + id); if (!card) return;
  var record = decision(id); card.dataset.decision = record.status;
  var badge = card.querySelector("[data-status-badge]"); badge.textContent = {accepted:"Accepted wording",rejected:"Rejected wording",pending:"Pending decision"}[record.status]; badge.className = "pill " + record.status;
  card.querySelectorAll("[data-status-choice]").forEach(function (item) { item.setAttribute("aria-pressed", String(item.dataset.statusChoice === record.status)); });
  card.querySelector("[data-custom-badge]").hidden = !isCustom(id);
}
function appendData(container, value) {
  if (value === null || value === undefined) { container.append(el("p","small muted","Not supplied")); return; }
  if (typeof value !== "object") { container.append(el("p","small exact-text",value)); return; }
  if (Array.isArray(value)) { value.forEach(function (item) { var block = el("div","finding"); appendData(block,item); container.append(block); }); return; }
  var dl = el("dl","data-list");
  Object.entries(value).forEach(function (pair) { if (pair[1] === undefined || pair[1] === null || pair[1] === "") return; dl.append(el("dt","",words(pair[0])),el("dd","",readable(pair[1]))); });
  container.append(dl);
}
function sourceBlock(source, title) {
  var details = el("details","details"), summary = el("summary","",title || "Exact source locator and text"); details.append(summary);
  appendData(details,source); return details;
}
function descriptionForFinding(item) {
  if (typeof item === "string") return {title:"Source finding",text:item};
  return {title:pick(item,["title","finding","id","topic"],"Source finding"),text:pick(item,["easy_summary","summary","assessment","rationale","interpretation","finding","description","issue","text"],"Open the source evidence for the full record.")};
}
function renderOverview() {
  var sourceSummary = DATA.summary || {};
  var original = Number(pick(sourceSummary,["editor_comments_already_in_original_review","original_editorial_comments","editorial_comments","original_comment_count"],32));
  if (!Number.isFinite(original) || original < 0) original = 32;
  var replies = list(DATA.author_replies).length, total = original + COMMENTS.length + replies;
  byId("total-records").textContent = total;
  var stats = byId("summary-stats"); stats.replaceChildren();
  [[original,"Original editorial comments","Linked through R01–R32"],[COMMENTS.length,"Additional reviewer comments","Exact Word comments and anchors"],[replies,"Author reply notes","Kept separate from reviewer requests"],[EDITS.length,"Shared paragraph drafts","One decision per AD identifier"]].forEach(function (item) { var node = el("div","stat"); node.append(el("strong","",item[0]),el("span","",item[1]),el("small","",item[2])); stats.append(node); });
  var findings = byId("key-findings"); findings.replaceChildren();
  var sourceFindings=list(DATA.supplement_findings), selected=sourceFindings.slice(0,2);
  var temporal=sourceFindings.find(function(item){return /temporal|>90/.test(item.title||"");});
  if(temporal && selected.indexOf(temporal)<0)selected.push(temporal);
  var loocv=EDITS.find(function(item){return /LOOCV/i.test(item.title||"");});
  if(loocv)selected.push(loocv);
  var optuna=list(DATA.author_replies).find(function(item){return /optuna/i.test(item.text||"");});
  if(optuna)selected.push(Object.assign({},optuna,{title:"The author reply about Optuna needs verification",summary:optuna.assessment}));
  if (!selected.length) selected = COMMENTS.slice(0,5).map(function (item) { return {title:item.title,summary:item.easy_summary,id:item.id}; });
  selected.forEach(function (item) {
    var content = descriptionForFinding(item), block = el("div","finding"); block.append(el("h3","",content.title),el("p","exact-text",content.text));
    if (typeof item === "object") block.append(sourceBlock(item,"Show the exact evidence"));
    findings.append(block);
  });
  findings.append(button("All source findings →","button small",function () { navigate("sources"); }));
}
function commentDecisionMatch(item, filter) {
  var ids = item.editIds || [];
  if (filter === "all") return true;
  if (filter === "none") return !ids.length;
  return ids.some(function (id) { return decision(id).status === filter; });
}
function renderComments() {
  var search = byId("comment-search").value.trim().toLocaleLowerCase(), filter = byId("comment-filter").value;
  var visible = COMMENTS.filter(function (item) { return (!search || JSON.stringify(item).toLocaleLowerCase().includes(search)) && commentDecisionMatch(item,filter); });
  byId("comment-result-count").textContent = visible.length + " of " + COMMENTS.length + " comments · expand a point to inspect the original source";
  var output = byId("comment-list"); output.replaceChildren();
  if (!visible.length) { output.append(el("p","empty","No comments match these filters.")); return; }
  visible.forEach(function (item) {
    var card = el("details","comment"); card.id = "comment-" + item.id;
    var summary = el("summary"), head = el("div","comment-head"); head.append(el("h3","",item.title || item.id),el("p","comment-summary",item.easy_summary || item.summary || ""));
    var badges = el("div","pills"); badges.append(pill(words(item.classification),"neutral")); if (item.status) badges.append(pill(words(item.status),"neutral"));
    (item.editIds || []).forEach(function (id) { badges.append(pill(id + " · " + decision(id).status,decision(id).status)); });
    head.append(badges); summary.append(el("span","comment-id",item.id),head); card.append(summary);
    var body = el("div","comment-body"); body.append(el("span","label","Original reviewer comment"),el("blockquote","quoted",item.comment_text || ""));
    if (item.anchor_text) body.append(el("span","label","Exact commented manuscript text"),el("blockquote","quoted",item.anchor_text));
    if (item.source) body.append(sourceBlock(item.source,"Document, Word comment ID and exact paragraph anchors"));
    if (list(item.pending_author_facts).length) { var pending = el("div","notice compact"); var inner = el("div"); inner.append(el("strong","","Still needed from the authors"),el("p","exact-text",readable(item.pending_author_facts))); pending.append(inner); body.append(pending); }
    if (item.implementation_note) { var note = el("p","source-location exact-text",item.implementation_note); body.append(note); }
    var related = list(item.related_review_ids); if (related.length) { var relatedRow = el("p","source-location"); relatedRow.append(el("strong","","Original editorial review: "),document.createTextNode(related.join(", ") + " · ")); var link=el("a","","open the original worksheet"); link.href="revision-review.html"; relatedRow.append(link); body.append(relatedRow); }
    var actions = el("div","comment-actions");
    (item.editIds || []).forEach(function (id) { actions.append(button("Review " + id + " →","button small soft",function () { jumpEdit(id); })); });
    if (!(item.editIds || []).length) actions.append(el("p","small muted","No replacement paragraph is attached. The source finding remains an author action."));
    body.append(actions); card.append(body); output.append(card);
  });
}
function renderEdits() {
  var search = byId("edit-search").value.trim().toLocaleLowerCase(), filter = byId("edit-filter").value;
  var visible = EDITS.filter(function (item) { var text = JSON.stringify(item) + " " + linkedComments(item.id).map(function (c) { return c.id; }).join(" ") + " " + decision(item.id).after; return (!search || text.toLocaleLowerCase().includes(search)) && (filter === "all" || filter === "custom" && isCustom(item.id) || decision(item.id).status === filter); });
  byId("edit-result-count").textContent = visible.length + " of " + EDITS.length + " shared paragraph drafts · edits are saved as you type";
  var output=byId("edit-list"); output.replaceChildren();
  if (!visible.length) { output.append(el("p","empty","No paragraphs match these filters.")); return; }
  visible.forEach(function (item) {
    var id=item.id, record=decision(id), card=el("article","edit-card"); card.id="edit-"+id; card.dataset.decision=record.status;
    var heading=el("div","edit-heading"), title=el("div","edit-title"); title.append(el("span","eyebrow",id+" · "+words(item.operation || "paragraph revision")),el("h3","",item.title || id),el("p","",item.suggested_section || ""));
    var status=pill("",record.status); status.dataset.statusBadge=""; heading.append(title,status); card.append(heading);
    var intro=el("div","edit-intro"); if(item.rationale) intro.append(el("p","exact-text",item.rationale));
    var related=el("div","pills"); related.style.marginTop="12px"; linkedComments(id).forEach(function (comment) { related.append(button(comment.id,"button small text",function () { jumpComment(comment.id); })); }); intro.append(related);
    if (item.source_locators) intro.append(sourceBlock(item.source_locators,"Exact original paragraph locators"));
    if (item.result_status) { var scope=el("p","source-location",item.result_status); intro.append(scope); }
    card.append(intro);
    var requirements=list(item.prerequisites); if(requirements.length) { var section=el("div","prerequisites"), box=el("div","notice compact"), inner=el("div"); inner.append(el("strong","","Before using this wording")); var ul=el("ul"); requirements.forEach(function (v) { ul.append(el("li","exact-text",readable(v))); }); inner.append(ul); box.append(inner); section.append(box); card.append(section); }
    var diff=el("div","diff-grid"), before=el("div","diff-panel before"), after=el("div","diff-panel after");
    var insertion=/insert/i.test(item.operation||"");
    var beforeLabel=el("div","diff-label"); beforeLabel.append(el("span","",insertion?"Source context":"Before"),el("span","",insertion?"Insertion reference; not replaced":"Exact source text")); before.append(beforeLabel,el("div","before-text",item.before || "[New paragraph; no source paragraph is replaced.]"));
    var afterLabel=el("div","diff-label"); afterLabel.append(el("label","","Proposed after"),el("span","","Editable author draft")); afterLabel.querySelector("label").htmlFor="after-"+id;
    var field=el("textarea","after-text"); field.id="after-"+id; field.value=record.after; field.spellcheck=true; field.setAttribute("aria-label","Replacement paragraph "+id);
    field.addEventListener("input",function () { var value=decision(id); value.after=field.value; if(value.status!=="pending") value.status="pending"; value.updated_at=new Date().toISOString(); persist(); updateSummary(); refreshEditCard(id); });
    after.append(afterLabel,field); diff.append(before,after); card.append(diff);
    var footer=el("div","edit-footer"), row=el("div","decision-row"), buttons=el("div","decision-buttons");
    [["accepted","Accept wording","button primary"],["rejected","Reject wording","button danger"],["pending","Keep pending","button"]].forEach(function (choice) { var control=button(choice[1],choice[2],function () { setStatus(id,choice[0]); }); control.dataset.statusChoice=choice[0]; control.setAttribute("aria-pressed",String(record.status===choice[0])); buttons.append(control); });
    var custom=pill("Edited draft","neutral"); custom.dataset.customBadge=""; custom.hidden=!isCustom(id); row.append(buttons,custom); footer.append(row);
    var notesLabel=el("label","notes-label","Your decision notes"); notesLabel.htmlFor="notes-"+id; var notes=el("textarea","edit-notes"); notes.id="notes-"+id; notes.value=record.notes; notes.placeholder="What should your co-authors know?"; notes.setAttribute("aria-label","Decision notes "+id);
    notes.addEventListener("input",function () { decision(id).notes=notes.value; decision(id).updated_at=new Date().toISOString(); persist(); });
    footer.append(notesLabel,notes,el("p","draft-hint","Editing accepted or rejected wording returns it to Pending. Notes do not change the decision."));
    footer.append(button("Restore the proposed draft","button small text",function () { field.value=item.after; decision(id).after=item.after; decision(id).status="pending"; decision(id).updated_at=new Date().toISOString(); persist(); updateSummary(); refreshEditCard(id); toast(id+" restored to the proposed draft; decision is pending."); }));
    card.append(footer); output.append(card); refreshEditCard(id);
  });
}
function renderSources() {
  var output=byId("source-list"); output.replaceChildren();
  list(DATA.sources).forEach(function (source) { var card=el("div","card source-card"); card.append(el("span","eyebrow",source.code || "Source document"),el("h3","",source.filename || "Supplied document")); var rest=Object.assign({},source); delete rest.code; delete rest.filename; appendData(card,rest); output.append(card); });
  [["reply-list",DATA.author_replies],["supplement-list",DATA.supplement_findings],["tracked-list",DATA.tracked_changes]].forEach(function (pair) { var target=byId(pair[0]); target.replaceChildren(); if(!list(pair[1]).length) target.append(el("p","small muted","No records supplied in this source dataset.")); else list(pair[1]).forEach(function (item,index) { var box=el("details","details"); box.append(el("summary","",pick(item,["title","id","description","document_code"],"Record "+(index+1)))); appendData(box,item); target.append(box); }); });
  byId("tracked-note").textContent=list(DATA.tracked_changes).length+" recorded change nodes. The exact additions/deletions and their locations are preserved below; tracked wording is not evidence of a new validation run.";
}
function markdownExport() {
  var value=counts(), lines=["# Additional Word review — editorial decisions","","> Acceptance concerns wording only. Prospective analyses, missing author facts and independent validation still require evidence.","","Source fingerprint: "+FINGERPRINT,"","Exported: "+new Date().toISOString(),"","Accepted: "+value.accepted+" · Rejected: "+value.rejected+" · Pending: "+value.pending,""];
  function paragraphSection(title,items) { lines.push("## "+title,""); if(!items.length) { lines.push("None.",""); return; } items.forEach(function (item) { var record=decision(item.id); lines.push("### "+item.id+" — "+item.title,"","Section: "+(item.suggested_section || "Author placement required"),"","Operation: "+words(item.operation||"paragraph revision"),"","Linked comments: "+linkedComments(item.id).map(function(c){return c.id;}).join(", "),"","Status: "+record.status+(isCustom(item.id)?" / custom wording":""),"",record.after,""); if(list(item.prerequisites).length) lines.push("Prerequisites: "+readable(item.prerequisites),""); if(record.notes) lines.push("Author notes: "+record.notes,""); if(item.result_status) lines.push("Evidence scope: "+item.result_status,""); }); }
  paragraphSection("Accepted revisions and insertions",EDITS.filter(function(item){return decision(item.id).status==="accepted";}));
  paragraphSection("Edited drafts still pending",EDITS.filter(function(item){return decision(item.id).status==="pending"&&isCustom(item.id);}));
  lines.push("## Complete decision log","");
  EDITS.forEach(function(item){var record=decision(item.id);lines.push("- "+item.id+" — "+record.status+(isCustom(item.id)?" (edited)":"")+": "+item.title);if(record.notes)lines.push("  Notes: "+record.notes.replace(/\n/g,"\n  "));});
  lines.push("","## Source documents","");list(DATA.sources).forEach(function(source){lines.push("- "+(source.code||"")+" "+(source.filename||"")+" — SHA256 "+(source.sha256||"not supplied"));});
  return lines.join("\n");
}
function escapedJSON(value) { return JSON.stringify(value).replace(/&/g,"\\u0026").replace(/</g,"\\u003c").replace(/>/g,"\\u003e").replace(/\u2028/g,"\\u2028").replace(/\u2029/g,"\\u2029"); }
function reviewedHTML() {
  var clone=document.documentElement.cloneNode(true), snapshot=envelope();
  snapshot.snapshot_id="export-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,9);
  clone.querySelector("#review-seed").textContent=escapedJSON(snapshot);
  clone.querySelector("#toast").hidden=true;
  clone.querySelectorAll("textarea").forEach(function(field){var id=field.id.replace(/^(after|notes)-/,"");if(EDIT_MAP.has(id))field.textContent=field.id.startsWith("after-")?decision(id).after:decision(id).notes;});
  return "<!doctype html>\n"+clone.outerHTML;
}
function download(name,content,type) { var blob=new Blob([content],{type:type}),url=URL.createObjectURL(blob),anchor=el("a");anchor.href=url;anchor.download=name;document.body.append(anchor);anchor.click();anchor.remove();setTimeout(function(){URL.revokeObjectURL(url);},10000); }
function importReview(payload) {
  if(!payload||payload.schema_version!==1||payload.review_kind!=="additional-word-review")throw new Error("Choose an Additional Word Review decisions JSON export.");
  if(payload.source_fingerprint!==FINGERPRINT)throw new Error("This file belongs to a different source version. Decisions were not changed.");
  var restored=validatedDecisions(payload.decisions);
  lastImport=JSON.parse(JSON.stringify(decisions));decisions=restored;persist();updateSummary();renderComments();renderEdits();byId("undo-import").hidden=false;
  byId("import-status").textContent="Restored "+EDITS.length+" shared paragraph records from the matching source version.";
}
document.querySelectorAll("[data-view]").forEach(function(item){item.addEventListener("click",function(){navigate(item.dataset.view);});});
document.querySelectorAll("[data-go]").forEach(function(item){item.addEventListener("click",function(){navigate(item.dataset.go);});});
document.querySelectorAll("[data-action]").forEach(function(item){item.addEventListener("click",function(){var action=item.dataset.action;if(action==="export-json")download("additional-review-decisions.json",JSON.stringify(envelope(),null,2),"application/json");if(action==="export-markdown")download("additional-review-paragraphs.md",markdownExport(),"text/markdown;charset=utf-8");if(action==="export-html")download("additional-review-reviewed.html",reviewedHTML(),"text/html;charset=utf-8");toast("Your review export is ready.");});});
["comment-search","comment-filter"].forEach(function(id){byId(id).addEventListener(id.endsWith("search")?"input":"change",renderComments);});
["edit-search","edit-filter"].forEach(function(id){byId(id).addEventListener(id.endsWith("search")?"input":"change",renderEdits);});
byId("import-file").addEventListener("change",async function(event){var file=event.target.files[0];if(!file)return;try{if(file.size>8000000)throw new Error("Choose a decisions file smaller than 8 MB.");importReview(JSON.parse(await file.text()));toast("Saved decisions restored.");}catch(error){byId("import-status").textContent=error.message;toast(error.message,true);}finally{event.target.value="";}});
byId("undo-import").addEventListener("click",function(){if(!lastImport)return;decisions=validatedDecisions(lastImport);lastImport=null;byId("undo-import").hidden=true;persist();updateSummary();renderComments();renderEdits();byId("import-status").textContent="Import undone; the previous decisions are restored.";toast("Import undone.");});
byId("nav-comment-count").textContent=COMMENTS.length;byId("nav-edit-count").textContent=EDITS.length;byId("source-fingerprint").textContent=FINGERPRINT;
renderOverview();renderSources();renderComments();renderEdits();updateSummary();navigate("overview",false);
window.AdditionalReview=Object.freeze({getState:function(){return envelope();},sourceFingerprint:FINGERPRINT,exportMarkdown:markdownExport,exportHTML:reviewedHTML,importReview:importReview,navigate:navigate,storageKey:STORAGE_KEY});
})();
</script>
</body>
</html>
'''


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    data = json.loads(args.source.read_text(encoding="utf-8"))
    page = build_html(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(page, encoding="utf-8")
    print(f"Built {args.output} ({len(data['items'])} comments; {len(data['proposed_edits'])} shared paragraph decisions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
