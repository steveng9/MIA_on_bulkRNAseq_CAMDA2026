#!/usr/bin/env python
"""Build the standalone comparison page of real against synthetic embeddings.

    python scripts/paper_embeddings.py          # fill artifacts/paper/embeddings.npz
    python scripts/embeddings_page.py           # -> artifacts/paper/page/index.html

One page per cohort selector, two sections:

  the grid       rows are PCA, t-SNE and UMAP, columns the seven generators, real
                 in blue against synthetic in orange.  This is the "which view
                 should the paper's fidelity figure use?" question.
  by class       one projection per cohort, fitted on the real rows alone, so a
                 point in the same place means the same thing in every panel;
                 the first column is the real training data and each column
                 after it one release, coloured by the class it was asked for.

The coordinates come from `scripts/paper_embeddings.py`'s cache, which is the
same source as the paper's own figures, so the page and the paper cannot drift
apart.  They are sent as base64 int16 at 1/8192 of the frame rather than as JSON
numbers: the first version of this page wrote the coordinates out as decimal
text and came to several megabytes for three cohorts, which is most of a minute
on a slow link before anything is drawn.  Five cohorts this way are under a
megabyte (2026-12-26).

Each view is normalised into a box of its own before quantising:

  pca          the real rows' range for that cohort, shared by every panel, so
               spread is comparable across the row and a release that spreads
               wider than the real data runs off the edge of its panel
  tsne, umap   fitted jointly on real plus one release, so the frame is that
               panel's own and the real points move from panel to panel
  by class     the real rows' t-SNE map for that cohort, shared by every panel
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import importlib.util  # noqa: E402

# scripts/ is not a package, so load the sibling by path: the page must use the
# same cohort order, generator names and cache as the paper's own figures.
_spec = importlib.util.spec_from_file_location(
    "paper_embeddings", Path(__file__).resolve().parent / "paper_embeddings.py")
_pe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pe)
CACHE, COHORTS, GENERATORS = _pe.CACHE, _pe.COHORTS, _pe.GENERATORS

OUT = ROOT / "artifacts" / "paper" / "page"
SCALE = 8192          # int16 counts per unit of the frame: +-4 frames, 1/8192 step


def b64(a: np.ndarray) -> str:
    """Quantise coordinates in frame units to int16 and base64 them."""
    q = np.clip(np.round(np.asarray(a, dtype=np.float64) * SCALE), -32768, 32767)
    return base64.b64encode(q.astype("<i2").tobytes()).decode()


def frame(*arrays: np.ndarray):
    """Centre and half-width that put `arrays` in [-1, 1], with a little margin."""
    z = np.vstack(arrays)
    lo, hi = z.min(0), z.max(0)
    c = (lo + hi) / 2
    h = np.maximum((hi - lo) / 2, 1e-9) * 1.06
    return c, h


def norm(a: np.ndarray, c, h) -> np.ndarray:
    return (np.asarray(a) - c) / h


def present(E, ds):
    return [g for g in GENERATORS if f"{ds}|{g}|pca" in E]


def build(E) -> dict:
    doc = {"split": 1, "views": ["pca", "tsne", "umap"], "cohorts": []}
    for ds, label in COHORTS.items():
        gens = present(E, ds)
        if not gens:
            continue
        classes = sorted(set(E[f"{ds}|real|label"]))
        idx = {c: i for i, c in enumerate(classes)}
        rp = E[f"{ds}|real|pca"]
        rs = E[f"{ds}|real|tsne_shared"]
        # one PCA frame and one shared-t-SNE frame per cohort, from the real rows
        pc, ph = frame(rp)
        sc, sh = frame(rs, *[E[f"{ds}|{g}|tsne_shared"] for g in gens])
        ru = E.get(f"{ds}|real|umap_shared")
        if ru is not None:
            uc, uh = frame(ru, *[E[f"{ds}|{g}|umap_shared"] for g in gens
                                 if f"{ds}|{g}|umap_shared" in E])
        co = {
            "key": ds, "label": label, "classes": classes,
            "n_train": int(len(rp)),
            "pca_var": [round(float(v), 3) for v in E[f"{ds}|variance"]],
            "real": {"y": base64.b64encode(
                         np.array([idx[c] for c in E[f"{ds}|real|label"]], dtype=np.int8)
                         .tobytes()).decode(),
                     "pca": b64(norm(rp, pc, ph)),
                     "shared": b64(norm(rs, sc, sh))},
            "by_class": ["pca", "shared"],
            "panels": [],
        }
        for g in gens:
            p = {"gen": GENERATORS[g],
                 "y": base64.b64encode(
                     np.array([idx.get(c, -1) for c in E[f"{ds}|{g}|label"]], dtype=np.int8)
                     .tobytes()).decode(),
                 "pca": b64(norm(E[f"{ds}|{g}|pca"], pc, ph)),
                 "shared": b64(norm(E[f"{ds}|{g}|tsne_shared"], sc, sh))}
            if ru is not None and f"{ds}|{g}|umap_shared" in E:
                p["ushared"] = b64(norm(E[f"{ds}|{g}|umap_shared"], uc, uh))
            for view, key in (("tsne", "tsne_joint"), ("umap", "umap_joint")):
                if f"{ds}|{g}|{key}" not in E:
                    continue
                r, s = E[f"{ds}|{g}|{key}_real"], E[f"{ds}|{g}|{key}"]
                c, h = frame(r, s)
                p[view] = {"real": b64(norm(r, c, h)), "syn": b64(norm(s, c, h))}
            co["panels"].append(p)
        if ru is not None:
            co["real"]["ushared"] = b64(norm(ru, uc, uh))
            if all("ushared" in p for p in co["panels"]):
                co["by_class"].append("ushared")
        doc["cohorts"].append(co)
    return doc


HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Real vs Synthetic Embeddings</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
:root {
  --bg: #fbfbf9; --panel: #ffffff; --ink: #14161a; --ink2: #50545c; --muted: #8a8d93;
  --rule: #e2e2dc; --real: #2a78d6; --syn: #eb6834; --chip: #eef0f3; --chip-on: #14161a; --chip-on-ink: #ffffff;
  --display: "Space Grotesk", "Inter", system-ui, sans-serif;
  --body: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121418; --panel: #191c21; --ink: #eef0f2; --ink2: #b3b7be; --muted: #7f848c;
  --rule: #2c3037; --real: #5a9bea; --syn: #f2895c; --chip: #23272e; --chip-on: #eef0f2; --chip-on-ink: #121418; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #121418; --panel: #191c21; --ink: #eef0f2; --ink2: #b3b7be; --muted: #7f848c;
  --rule: #2c3037; --real: #5a9bea; --syn: #f2895c; --chip: #23272e; --chip-on: #eef0f2; --chip-on-ink: #121418; color-scheme: dark }
* { box-sizing: border-box }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: var(--body); font-size: 15px; line-height: 1.55;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 28px 56px; }
.wrap { max-width: 1320px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }
h1 { font-family: var(--display); font-weight: 600; font-size: 26px; line-height: 1.2; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-weight: 600; font-size: 17px; margin: 0 0 6px; }
p { margin: 0; max-width: 68ch; color: var(--ink2); }
.lede { color: var(--ink2); max-width: 72ch; }
.controls { display: flex; flex-wrap: wrap; gap: 14px 28px; align-items: center; }
.group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.group > span { font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.seg { display: inline-flex; background: var(--chip); border-radius: 8px; padding: 3px; gap: 2px; flex-wrap: wrap; }
.seg button { font: 500 13px var(--body); color: var(--ink2); background: transparent; border: 0; padding: 6px 12px; border-radius: 6px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--chip-on); color: var(--chip-on-ink); }
.seg button:focus-visible { outline: 2px solid var(--real); outline-offset: 2px; }
.legend { display: flex; gap: 18px; font-size: 13px; color: var(--ink2); flex-wrap: wrap; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; }
.scroll { overflow-x: auto; background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 14px 14px 10px; }
.grid { display: grid; gap: 8px; min-width: 1080px; }
.grid.g7 { grid-template-columns: 92px repeat(7, minmax(132px, 1fr)); }
.grid.g8 { grid-template-columns: 92px repeat(8, minmax(118px, 1fr)); min-width: 1160px; }
.colhead { font: 600 12.5px var(--body); color: var(--ink); text-align: center; padding-bottom: 2px; align-self: end; }
.rowhead { display: flex; flex-direction: column; justify-content: center; gap: 2px; }
.rowhead b { font-family: var(--display); font-size: 15px; font-weight: 600; }
.rowhead small { font-size: 11px; color: var(--muted); line-height: 1.3; }
.cell { position: relative; aspect-ratio: 1; border: 1px solid var(--rule); border-radius: 4px; overflow: hidden; }
.cell canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
.cell .na { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 11.5px; color: var(--muted); text-align: center; padding: 8px; }
.foot { font-size: 12px; color: var(--muted); margin-top: 8px; }
.section { display: flex; flex-direction: column; gap: 14px; }
.classes { display: flex; gap: 6px; flex-wrap: wrap; }
.classes button { font: 500 12.5px var(--body); background: var(--chip); color: var(--ink2); border: 0; border-radius: 999px; padding: 5px 11px; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; }
.classes button[aria-pressed="true"] { background: var(--chip-on); color: var(--chip-on-ink); }
.classes i { width: 8px; height: 8px; border-radius: 50%; }
.notes { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 22px 36px; }
.notes > div { min-width: 0; }
.notes p + p { margin-top: 8px; }
hr { border: 0; border-top: 1px solid var(--rule); margin: 8px 0 0; }
</style>
</head>
<body>
<div class="wrap">
  <header style="display:flex;flex-direction:column;gap:8px">
    <h1>PCA, t-SNE or UMAP for the fidelity figure?</h1>
    <p class="lede">Each row below is one candidate for the paper's real-against-synthetic figure. Blue points are the donors a generator was trained on (the members of split 1), orange points are the synthetic profiles it released, all on the 978 landmark genes. A faithful generator's orange points sit on top of the blue ones.</p>
  </header>
  <div class="controls">
    <div class="group"><span>Cohort</span><div class="seg" id="cohort"></div></div>
    <div class="group"><span>Show</span><div class="seg" id="show">
      <button data-v="both" aria-pressed="true">Both</button><button data-v="real" aria-pressed="false">Real only</button><button data-v="syn" aria-pressed="false">Synthetic only</button></div></div>
    <div class="legend"><span><i style="background:var(--real)"></i>real training donors</span><span><i style="background:var(--syn)"></i>synthetic</span></div>
  </div>
  <div>
    <div class="scroll"><div class="grid g7" id="grid"></div></div>
    <div class="foot" id="foot"></div>
  </div>

  <section class="section" aria-labelledby="cls-h">
    <div style="display:flex;flex-direction:column;gap:6px">
      <h2 id="cls-h">Coloured by class, side by side</h2>
      <p>The first column is the real training data; each column after it is one release, coloured by the class label it was generated for. Every panel of a cohort uses one projection fitted on the real data alone, so a point in the same place means the same thing in every panel. Click a class to pick it out.</p>
    </div>
    <div class="classes" id="classes" aria-label="Classes"></div>
    <div class="scroll"><div class="grid g8" id="grid2"></div></div>
    <div class="foot" id="foot2"></div>
    <div class="notes">
      <div><h2>How these rows are computed</h2>
        <p><b>PCA.</b> The same two components as the PCA row above, fitted on the real training data; each release is projected into them. The frame is the real data's range plus a margin, so a release that spreads wider runs off the edge.</p>
        <p><b>t-SNE and UMAP.</b> One map per cohort fitted on the real training data (50 principal components; t-SNE perplexity 30, openTSNE; UMAP 30 neighbours, minimum distance 0.3); each release is then placed into that map without moving the real points.</p></div>
      <div><h2>Reading the t-SNE row</h2>
        <p>A placed point lands beside the real profiles it is nearest to, however far it is from them. So these rows show which class a synthetic profile resembles, and whether each class's profiles land in that class's island. They do not show how close the release is to the real data; the joint rows above show that.</p>
        <p>This is the view to read when the two-colour grid above is hard to judge: the real data is its own column rather than a blue cloud repeated under every release, so nothing is drawn twice and the colour is free to carry the class.</p></div>
    </div>
  </section>

  <hr>
  <div class="notes">
    <div><h2>How each row is computed</h2>
      <p><b>PCA.</b> Two components fitted on the real training donors; the synthetic profiles are projected into them. Every panel of a cohort shares the same axes, so the real points are in the same place in each panel.</p>
      <p><b>t-SNE and UMAP.</b> Fitted separately for each panel, on the real and synthetic profiles together, after reducing to 50 principal components (t-SNE perplexity 30; UMAP 30 neighbours, minimum distance 0.3). The real points therefore move from panel to panel.</p></div>
    <div><h2>What to look for</h2>
      <p>PCA shows spread: the two DP graphical models collapse towards the class centres, and MVN and NoisyDiffusion spread wider than the real data on TCGA-BRCA. It hides the tissue structure of the larger cohorts in one blob.</p>
      <p>t-SNE separates the tissues and still shows, inside each cluster, whether orange covers blue. The DP graphical models sit beside the real clusters, not on them.</p>
      <p>UMAP packs each tissue into a dot on the larger cohorts, so the overlap inside a cluster is hard to see.</p></div>
    <div><h2>Limits of this preview</h2>
      <p>One split, and at most 1,200 real and 1,200 synthetic profiles per panel, drawn at random. The paper figure would use every profile and the journal's fonts.</p>
      <p>ALS is the only cohort whose DP-PGM column is not the challenge's own release: an empty top bin makes that code read past the end of its quantile array, so ALS uses the same generator with the empty-bin mean corrected.</p></div>
  </div>
</div>
<script id="data" type="application/json">
"""

TAIL = """
</script>
<script>
(() => {
const DOC = JSON.parse(document.getElementById("data").textContent);
const grid = document.getElementById("grid"), grid2 = document.getElementById("grid2");
const cohortSeg = document.getElementById("cohort"), showSeg = document.getElementById("show");
const classSeg = document.getElementById("classes");
const foot = document.getElementById("foot"), foot2 = document.getElementById("foot2");
const ROWS = [["pca", "PCA", "two components of the real data"],
              ["tsne", "t-SNE", "fitted on real + release together"],
              ["umap", "UMAP", "fitted on real + release together"]];
// Twelve hues, because TCGA-COMBINED has twelve classes and GTEx ten; eight
// made two tissues share a colour in the same panel.
const CLS = ["#2a78d6", "#eb6834", "#2f9e6f", "#9a62d6", "#d4a128", "#d6457f",
             "#39a7bd", "#7f9c3a", "#a65a2a", "#5c6ae0", "#c43b3b", "#6b7280"];
let ci = 0, show = "both", pick = -1;

const dec = s => { const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  return u; };
const xy = s => { const u = dec(s); return new Int16Array(u.buffer, 0, u.length >> 1); };

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function canvas(cell) {
  const c = document.createElement("canvas"), r = window.devicePixelRatio || 1;
  const w = cell.clientWidth || 132, h = cell.clientHeight || w;
  c.width = Math.round(w * r); c.height = Math.round(h * r);
  cell.appendChild(c);
  return c.getContext("2d");
}

// Points arrive as int16 at 1/8192 of the frame, in [-1, 1] but for the PCA row,
// where a release that spreads wider than the real data is meant to run off the
// edge of its panel.  Draw with 6% padding, y down.
function dots(ctx, pts, colour, alpha) {
  const w = ctx.canvas.width, h = ctx.canvas.height, pad = 0.06, r = Math.max(1, w / 150);
  ctx.fillStyle = colour; ctx.globalAlpha = alpha;
  for (let i = 0; i < pts.length; i += 2) {
    const x = (pts[i] / 8192 * (1 - pad) + 1) / 2 * w;
    const y = (1 - (pts[i + 1] / 8192 * (1 - pad) + 1) / 2) * h;
    if (x < -r || x > w + r || y < -r || y > h + r) continue;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function dotsByClass(ctx, pts, y, picked) {
  const w = ctx.canvas.width, h = ctx.canvas.height, pad = 0.06, r = Math.max(1, w / 150);
  for (let i = 0, j = 0; i < pts.length; i += 2, j++) {
    const k = y[j];
    const on = picked < 0 || k === picked;
    ctx.fillStyle = CLS[((k % CLS.length) + CLS.length) % CLS.length];
    ctx.globalAlpha = on ? 0.5 : 0.07;
    const x = (pts[i] / 8192 * (1 - pad) + 1) / 2 * w;
    const v = (1 - (pts[i + 1] / 8192 * (1 - pad) + 1) / 2) * h;
    if (x < -r || x > w + r || v < -r || v > h + r) continue;
    ctx.beginPath(); ctx.arc(x, v, r, 0, 6.2832); ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function head(text) {
  const d = document.createElement("div"); d.className = "colhead"; d.textContent = text;
  return d;
}
function cell() { const d = document.createElement("div"); d.className = "cell"; return d; }
function na(where, text) {
  const s = document.createElement("div"); s.className = "na"; s.textContent = text;
  where.appendChild(s);
}

function renderGrid(co) {
  grid.textContent = "";
  grid.appendChild(head(""));
  co.panels.forEach(p => grid.appendChild(head(p.gen)));
  const REAL = css("--real"), SYN = css("--syn");
  for (const [key, title, sub] of ROWS) {
    const rh = document.createElement("div"); rh.className = "rowhead";
    rh.innerHTML = `<b></b><small></small>`;
    rh.querySelector("b").textContent = title;
    rh.querySelector("small").textContent = sub;
    grid.appendChild(rh);
    for (const p of co.panels) {
      const c = cell(); grid.appendChild(c);
      const has = key === "pca" ? !!p.pca : !!p[key];
      if (!has) { na(c, "not computed"); continue; }
      const ctx = canvas(c);
      const real = key === "pca" ? xy(co.real.pca) : xy(p[key].real);
      const syn = key === "pca" ? xy(p.pca) : xy(p[key].syn);
      if (show !== "syn") dots(ctx, real, REAL, 0.45);
      if (show !== "real") dots(ctx, syn, SYN, 0.45);
    }
  }
  foot.textContent = `${co.label}: ${co.n_train.toLocaleString()} real training profiles`
    + ` (PC1 ${(co.pca_var[0] * 100).toFixed(1)}%, PC2 ${(co.pca_var[1] * 100).toFixed(1)}% of variance),`
    + ` split 1, at most 1,200 points per colour.`;
}

function renderClasses(co) {
  classSeg.textContent = "";
  const all = document.createElement("button");
  all.textContent = "All classes"; all.setAttribute("aria-pressed", pick < 0 ? "true" : "false");
  all.addEventListener("click", () => { pick = -1; render(); });
  classSeg.appendChild(all);
  co.classes.forEach((name, k) => {
    const b = document.createElement("button");
    b.setAttribute("aria-pressed", pick === k ? "true" : "false");
    const i = document.createElement("i"); i.style.background = CLS[k % CLS.length];
    b.appendChild(i); b.appendChild(document.createTextNode(name));
    b.addEventListener("click", () => { pick = pick === k ? -1 : k; render(); });
    classSeg.appendChild(b);
  });
}

function renderByClass(co) {
  grid2.textContent = "";
  grid2.appendChild(head(""));
  grid2.appendChild(head("Real training data"));
  co.panels.forEach(p => grid2.appendChild(head(p.gen)));
  const LABEL = {pca: ["PCA", "real axes, shared"], shared: ["t-SNE", "real map, shared"],
                 ushared: ["UMAP", "real map, shared"]};
  const rows = (co.by_class || ["pca", "shared"]).map(k => [k, ...LABEL[k]]);
  for (const [key, title, sub] of rows) {
    const rh = document.createElement("div"); rh.className = "rowhead";
    rh.innerHTML = `<b></b><small></small>`;
    rh.querySelector("b").textContent = title;
    rh.querySelector("small").textContent = sub;
    grid2.appendChild(rh);
    const yr = new Int8Array(dec(co.real.y).buffer);
    let c = cell(); grid2.appendChild(c);
    dotsByClass(canvas(c), xy(co.real[key]), yr, pick);
    for (const p of co.panels) {
      c = cell(); grid2.appendChild(c);
      dotsByClass(canvas(c), xy(p[key]), new Int8Array(dec(p.y).buffer), pick);
    }
  }
  foot2.textContent = `${co.classes.length} classes;`
    + ` ${co.n_train.toLocaleString()} real and up to 1,200 synthetic profiles per panel, split 1.`;
}

function render() {
  const co = DOC.cohorts[ci];
  [...cohortSeg.children].forEach((b, i) => b.setAttribute("aria-pressed", i === ci ? "true" : "false"));
  [...showSeg.children].forEach(b => b.setAttribute("aria-pressed", b.dataset.v === show ? "true" : "false"));
  renderGrid(co);
  renderClasses(co);
  renderByClass(co);
}

DOC.cohorts.forEach((co, i) => {
  const b = document.createElement("button");
  b.textContent = co.label;
  b.addEventListener("click", () => { ci = i; pick = -1; render(); });
  cohortSeg.appendChild(b);
});
showSeg.addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  show = b.dataset.v; render();
});
let t; window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(render, 150); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
new MutationObserver(render).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
render();
})();
</script>
</body>
</html>
"""


def main() -> None:
    if not CACHE.exists():
        sys.exit(f"no cache at {CACHE}; run scripts/paper_embeddings.py first")
    E = dict(np.load(CACHE, allow_pickle=False))
    doc = build(E)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(
        HEAD + json.dumps(doc, separators=(",", ":")) + TAIL)
    mb = (OUT / "index.html").stat().st_size / 1e6
    rows = ", ".join(f"{c['label']} ({len(c['panels'])})" for c in doc["cohorts"])
    print(f"wrote {OUT / 'index.html'} ({mb:.2f} MB): {rows}")


if __name__ == "__main__":
    main()
