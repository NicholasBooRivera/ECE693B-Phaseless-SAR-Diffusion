#!/usr/bin/env python3
"""
results_table.py -- every method tried, in one comparable table for the report.

    python results_table.py                 # data v3, validation -> results/RESULTS_v3_val.md + .csv
    python results_table.py --split test

Collects:
  * every scored reconstruction in runs/eval/<data>_<split>/*.json (eval_recon.py): reference rows, raw inputs,
    regression, and every diffusion variant (recipe x sampler x number of samples K);
  * the detectors trained directly on a degraded input (runs/det_*<data-suffix>a/eval_val.csv, validation only).
Every row is scored on the same scenes by the same BP-trained detector (except detector-on-input rows, which
are their own detector), so rows compare directly. Columns are defined at the bottom of the markdown file.
"""
import argparse
import csv
import json
from pathlib import Path

from common import DATA, RUNS

HERE = Path(__file__).resolve().parent
INPUT_ORDER = {"BPj": 0, "ENVj": 1, "ENVSj": 2}
FAMILY_ORDER = {"reference": 0, "input": 1, "detector on input": 2, "regression": 3, "diffusion": 4,
                "diffusion+consistency": 5}
COLS = [("skill", "Skill"), ("tgt_skill", "Target skill"), ("rng_skill", "Range skill"),
        ("xr_skill", "Cross-range skill"), ("cpm_vis", "Detection"), ("pd_vis@T", "Pd@T"), ("fa@T", "FA@T"),
        ("empty_fire@0.5", "Empty fire"), ("unc_corr", "Unc. r"), ("ms_per_sample", "ms/sample")]


def recipe_label(r):
    c = r.get("recipe") or {}
    if not c:
        return ""
    param = c.get("param") or "eps"
    if param == "bridge":
        s = f"InDI bridge (noise {c.get('bridge_noise', 0.2)})"
    else:
        s = {"eps": "eps-pred", "v": "v-pred"}[param] + f", {c.get('schedule') or 'linear'}"
        if c.get("min_snr"):
            s += f", Min-SNR {c['min_snr']:g}"
    if c.get("cond_drop"):
        s += f", y dropped {c['cond_drop']:.0%} (CFG)"
    if c.get("residual"):
        s += f", residual on {c['residual']}"
    return s


def sampler_label(r):
    o = r.get("sampler_opts")
    if not o:
        return "DDIM 50, eta 0" if r.get("family") in ("diffusion", "diffusion+consistency") else ""
    if (r.get("recipe") or {}).get("param") == "bridge":
        s = f"InDI {o['steps']} steps"
    elif o["sampler"] == "heun":
        s = f"Heun {o['steps']} ({2 * o['steps'] - 1} evals), churn {o['churn']:g}"
    else:
        s = f"DDIM {o['steps']}, eta {o['eta']:g}"
    if o.get("w"):
        s += f", CFG w {o['w']:g}"
    return s


def method_label(r):
    m = r["method"]
    if r["family"] == "diffusion":
        return r.get("run", m.split(":")[1].split("@")[0].split("/")[0])
    if r["family"] == "diffusion+consistency":         # rw:<run@spec>/best | /wmean_tau<t>
        return f'{r.get("run")} -> consistency {m.rsplit("/", 1)[1]}'
    return m


def load_rows(split):
    out_dir = RUNS / "eval" / f"{DATA}_{split}"
    rows = []
    for p in sorted(out_dir.glob("*.json")):
        if p.name.endswith(".time.json"):
            continue
        r = json.loads(p.read_text())
        m = r["method"]
        if "family" not in r:                           # results scored before metadata was recorded
            kind = m.split(":")[0].split("/")[0]
            r["family"] = {"input": "input", "reg": "regression", "ddpm": "diffusion"}.get(kind, "reference")
            if kind == "input":
                r["input"] = m.split(":")[1]
            if kind in ("reg", "ddpm"):
                run = m.split(":")[1].split("/")[0].split("@")[0]
                r["run"] = run
                cfg = RUNS / run / "config.json"
                if not cfg.exists():
                    cfg = RUNS / f"{run}_cloud" / "config.json"
                if cfg.exists():
                    c = json.loads(cfg.read_text())
                    r["input"] = c.get("cond")
                    if kind == "ddpm":
                        r["recipe"] = {k: c.get(k) for k in ("cond", "param", "schedule", "min_snr", "cond_drop",
                                                             "residual", "bridge_noise", "steps")}
            if "/mean" in m:
                r["k_used"] = int(m.rsplit("/mean", 1)[1])
            elif "/s1" in m:
                r["k_used"] = 1
        if m == "input:BPT":                             # clutter-free target-only image: a ceiling
            r["family"] = "reference"
        if r.get("sec_per_sample") is not None:
            r["ms_per_sample"] = 1e3 * r["sec_per_sample"]
        r["file"] = p.name
        rows.append(r)
    if split == "val":                                  # detectors trained directly on a degraded input
        for d in sorted(RUNS.glob("det_*_v3a" if DATA == "v3" else "det_*")):
            cfg_p, ev = d / "config.json", d / "eval_val.csv"
            if not (cfg_p.exists() and ev.exists()):
                continue
            cfg = json.loads(cfg_p.read_text())
            if cfg.get("data", "v2") != DATA or cfg.get("input", "BP") == "BP":
                continue
            inp = cfg["input"]
            with open(ev, newline="") as f:
                evs = [e for e in csv.DictReader(f) if e.get("channel") == inp]
            if not evs:
                continue
            best = max(evs, key=lambda e: float(e["cpm"]))   # the run's own checkpoint criterion
            rows.append({"method": f"detector:{d.name}", "family": "detector on input", "input": inp,
                         "run": d.name, "cpm_vis": float(best["cpm_vis"]),
                         "empty_fire@0.5": float(best["empty_fire@0.5"]), "file": f"{d.name}/eval_val.csv",
                         "note": f"own detector, step {best['step']}, loc. error {float(best['loc_err_cm@0.5']):.1f} cm"})
    return rows


def sort_key(r):
    return (INPUT_ORDER.get(r.get("input"), -1) if r["family"] != "reference" else -2,
            FAMILY_ORDER.get(r["family"], 9), recipe_label(r), sampler_label(r), r.get("k_used") or 0, r["method"])


def fmt(v, key):
    if v is None or v == "":
        return ""
    if key == "ms_per_sample":
        return f"{v:.1f}"
    return f"{v:.3f}" if key in ("unc_corr",) else f"{v:.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()
    rows = sorted(load_rows(args.split), key=sort_key)
    # A K=32 run re-scores the mean of 8 and the single sample of an older K=8 run (same seed, same samples):
    # keep one row per (method, recipe, sampler, K), preferring the newer one that records timing.
    best = {}
    for r in rows:
        key = (r["family"], r.get("input"), method_label(r), recipe_label(r), sampler_label(r), r.get("k_used"))
        if key not in best or (r.get("ms_per_sample") is not None and best[key].get("ms_per_sample") is None):
            best[key] = r
    rows = [r for r in rows if best.get((r["family"], r.get("input"), method_label(r), recipe_label(r),
                                         sampler_label(r), r.get("k_used"))) is r]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stem = out / f"RESULTS_{DATA}_{args.split}"

    head = ["Input", "Family", "Method", "Recipe", "Sampler", "K"] + [c[1] for c in COLS] + ["Notes"]
    with open(stem.with_suffix(".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head + ["file"])
        for r in rows:
            w.writerow([r.get("input", ""), r["family"], method_label(r), recipe_label(r), sampler_label(r),
                        r.get("k_used", "")] + [r.get(k, "") for k, _ in COLS] + [r.get("note", ""), r["file"]])

    n_sc = next((r["n_scenes"] for r in rows if "n_scenes" in r), "?")
    n_vis = next((r["n_visible"] for r in rows if "n_visible" in r), "?")
    det = next((r["detector"] for r in rows if "detector" in r), "?")
    md = [f"# All methods, data {DATA}, {args.split} ({n_sc} scenes, {n_vis} targets with SCR > 6 dB)", "",
          f"Generated by `results_table.py` from `runs/eval/{DATA}_{args.split}/`; do not edit by hand. "
          f"Every reconstruction is scored by the same BP-trained detector (`{det}`).", ""]
    groups = [("Reference rows", lambda r: r["family"] == "reference")] + \
             [(f"Input {i}", lambda r, i=i: r["family"] != "reference" and r.get("input") == i) for i in INPUT_ORDER]
    for title, sel in groups:
        g = [r for r in rows if sel(r)]
        if not g:
            continue
        md += [f"## {title}", "", "| " + " | ".join(head[1:]) + " |", "|" + "---|" * (len(head) - 1)]
        for r in g:
            md.append("| " + " | ".join([r["family"], f"`{method_label(r)}`", recipe_label(r), sampler_label(r),
                                         str(r.get("k_used", ""))] + [fmt(r.get(k), k) for k, _ in COLS] +
                                        [r.get("note", "")]) + " |")
        md.append("")

    md += ["## Best row per input and family (by Detection)", "",
           "Picked on this split, so the diffusion row is optimistically selected among its variants.", "",
           "| Input | Family | Method | Recipe | Sampler | K | Detection | FA@T | Skill | Cross-range skill |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for inp in INPUT_ORDER:
        for fam in ("input", "detector on input", "regression", "diffusion"):
            g = [r for r in rows if r.get("input") == inp and r["family"] == fam and r.get("cpm_vis") is not None]
            if g:
                b = max(g, key=lambda r: r["cpm_vis"])
                md.append(f"| {inp} | {fam} | `{method_label(b)}` | {recipe_label(b)} | {sampler_label(b)} | "
                          f"{b.get('k_used', '')} | {fmt(b.get('cpm_vis'), 'x')} | {fmt(b.get('fa@T'), 'x')} | "
                          f"{fmt(b.get('skill'), 'x')} | {fmt(b.get('xr_skill'), 'x')} |")
    md += ["", "## Columns", "",
           "- **Skill**: 1 - MSE / MSE(mean training image); 0 = no better than ignoring the input, 1 = perfect.",
           "- **Target skill**: the same inside 5 x 5 patches around the targets. **Range / cross-range skill**: on "
           "the range and cross-range profiles (shape only).",
           "- **Detection**: mean detection rate of SCR > 6 dB targets over 0.125-2 false alarms per scene "
           "(footprint matching, apparent-position labels). About +/-0.044 (95%) on 497 targets.",
           "- **Pd@T, FA@T**: detection rate and false alarms per scene at the threshold that gives correct BP 0.5 "
           "false alarms per scene. FA@T above 0.5 = artifacts added by the reconstruction.",
           "- **Empty fire**: share of empty scenes (54 in val, +/-0.13) where the detector fires, at the method's "
           "own 0.5-false-alarm threshold. Correct BP itself fires on about half, so compare against it.",
           "- **Unc. r**: correlation of the per-pixel spread over K samples with the per-pixel error.",
           "- **K**: 1 = a single diffusion sample; K > 1 = mean of K samples.",
           "- **ms/sample**: sampling time per image per sample on the GPU that scored it.",
           "- **Detector on input** rows use their own detector trained on that input; there is no image, so "
           "image metrics and FA@T are blank."]
    stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows -> {stem.with_suffix('.md')} and .csv")


if __name__ == "__main__":
    main()
