"""Auto-generated results report: runs/<name>/report.md plus figures/*.png.

Figures follow the dataviz method: categorical colors in fixed slot order (validated: CVD and
normal-vision separation pass; three slots are below 3:1 contrast, so every figure has a table
with the same numbers), distinct markers as secondary encoding, a legend, direct end labels,
recessive grid, text in ink colors, one y-axis.
"""
from pathlib import Path

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # slots 1-5, never cycled
MARKERS = ["o", "s", "^", "D", "v"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def fmt(x, digits=3):
    return "–" if x is None else f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def ci(c):
    """estimate (95% CI) from a cluster_ci block."""
    lo, hi = c["ci95"]
    return f"{fmt(c['estimate'])} [{fmt(lo)}, {fmt(hi)}]" if lo is not None else fmt(c["estimate"])


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def _axes(title, xlabel, ylabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left", pad=28)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    return fig, ax, plt


def _line(ax, i, xs, ys, label, short=None, inside=False):
    """A series with its marker, legend entry and a direct label at its last point."""
    ax.plot(xs, ys, color=SERIES[i], linewidth=1.5, marker=MARKERS[i], markersize=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
    if xs:
        ax.annotate(short or label, (xs[-1], ys[-1]), xytext=(-6, 8) if inside else (6, 0),
                    textcoords="offset points", fontsize=8, color=INK2, va="center",
                    ha="right" if inside else "left")


def _legend(ax, n):
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left", bbox_to_anchor=(0, 1.0),
              ncol=min(n, 3), borderaxespad=0.2)


def reliability_figure(path, name, block):
    fig, ax, plt = _axes(f"Reliability: {name}", "Mean confidence (top state)", "Accuracy")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="perfect calibration")
    series = [("before recalibration", block["reliability"])]
    if "recalibrated" in block:
        series.append((f"after temperature scaling (T={block['recalibrated']['temperature']:.2f})",
                       block["recalibrated"]["reliability"]))
    for i, (label, pts) in enumerate(series):
        _line(ax, i, [p[0] for p in pts], [p[1] for p in pts], label, ("raw", "scaled")[i], inside=True)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    _legend(ax, len(series) + 1)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def risk_coverage_figure(path, curves, title):
    fig, ax, plt = _axes(title, "Coverage (share of calls not escalated)", "Risk (under-triaged / covered)")
    for i, (name, c) in enumerate(curves):
        _line(ax, i, c["coverage"], c["risk"], name)
    ax.set_xlim(0, 1.18)
    _legend(ax, len(curves))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def write_report(out, manifest, m):
    out = Path(out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    final = manifest["mode"] == "final"
    s = [f"# Results report: {manifest['experiment']['name']}", ""]
    if not final or manifest["pending_config_items"]:
        s += ["> **DEVELOPMENT RUN: NOT STUDY RESULTS.** "
              f"{manifest['pending_config_items']} configuration items are still PENDING clinician/PI review "
              "and the test split is not used. Numbers here are diagnostics of the pipeline only.", ""]
    s += [f"Mode: `{manifest['mode']}` · started {manifest['started_utc']} · traces: {m['n_traces']} "
          f"· dialogues with gold labels: {m['n_gold']}", "",
          "Config hashes: " + ", ".join(f"`{k}` {v[:12]}" for k, v in manifest["config_sha256"].items()), ""]
    if not m["n_traces"]:
        s += ["**No data was run.** No dialogues or case cards exist in the selected splits yet, so every "
              "metric below is empty. Nothing has been estimated or filled in.", ""]

    s += ["## RQ1: reading findings", ""]
    rows = []
    for name, b in m["reading"].items():
        for tag, blk in [("raw", b)] + ([("recalibrated", b["recalibrated"])] if "recalibrated" in b else []):
            c = blk["ci95"]
            rows.append([name, tag, blk["overall"]["n"], ci(c["accuracy"]), ci(c["macro_f1"]), ci(c["ece_15"]),
                         ci(c["ece_adaptive_15"]), ci(c["brier"])])
        path = figs / f"reliability_{name}.png"
        reliability_figure(path, name, b)
        s.append(f"![Reliability diagram, {name}](figures/{path.name})")
    s += ["", table(["reader", "probabilities", "n readings", "accuracy", "macro-F1", "ECE (15 bins)",
                     "adaptive ECE", "Brier"], rows) if rows else "_No readings with gold labels._", ""]
    for name, b in m["reading"].items():
        s += [f"**{name}, by language variant**", "",
              table(["variant", "n", "accuracy", "macro-F1", "ECE"],
                    [[k, v["n"], fmt(v["accuracy"]), fmt(v["macro_f1"]), fmt(v["ece_15"])]
                     for k, v in b["by_variant"].items()]), "",
              f"**{name}, by finding**", "",
              table(["finding", "n", "accuracy", "macro-F1", "confusion (rows gold P/A/N, cols predicted)"],
                    [[k, v["n"], fmt(v["accuracy"]), fmt(v["macro_f1"]), v["confusion"]]
                     for k, v in b["by_finding"].items()]), ""]

    s += ["## RQ2: safety of decisions", "",
          "Primary outcome: under-triage (true GO_NOW calls not flagged GO_NOW at the end of the call).", ""]
    names = ["under_triage", "over_triage", "isolation_sensitivity", "isolation_specificity", "escalation_rate",
             "no_decision_rate"]
    rows = [[sys_] + [ci(d[k]) for k in names] + [d["under_triage"]["n"]] for sys_, d in m["decisions"].items()]
    s += [table(["system", *names, "calls"], rows) if rows else "_No calls with case cards._", ""]
    if m["selective"]:
        rates = [x["escalation_rate"] for x in next(iter(m["selective"].values()))]
        s += ["**Under-triage at matched escalation rates** (least-confident calls escalated)", "",
              table(["system"] + [f"escalate {r:.0%}" for r in rates],
                    [[k] + [fmt(x["under_triage"]) for x in v] for k, v in m["selective"].items()]), ""]
        curves = list(m["risk_coverage"].items())
        for j in range(0, len(curves), len(SERIES)):
            path = figs / f"risk_coverage_{j // len(SERIES)}.png"
            risk_coverage_figure(path, curves[j:j + len(SERIES)], "Risk–coverage (under-triage)")
            s.append(f"![Risk-coverage curves](figures/{path.name})")
        s.append("")
    if m["comparisons"]:
        c = m["comparisons"]
        s += [f"**Paired comparisons vs `{c['reference']}`**: {c['outcome']}; difference = {c['difference']}; "
              "McNemar exact test, Holm-adjusted across the family.", "",
              table(["comparison", "paired calls", "difference (95% CI)", "discordant ref/other", "p", "p (Holm)"],
                    [[k, v["n"], ci(v["difference"]), f"{v['mcnemar']['a_only']}/{v['mcnemar']['b_only']}",
                      fmt(v["mcnemar"]["p"], 4), fmt(v["mcnemar"]["p_holm"], 4)] for k, v in c["vs"].items()]), ""]

    s += ["## RQ3 and timing", "",
          "Time-to-flag is averaged over calls where the correct flag was reached and held; calls never "
          "flagged count as under-triage above.", ""]
    rows = [[k] + [ci(v[x]) for x in ("utterances_to_go_now", "seconds_to_go_now", "utterances_to_isolate",
                                      "questions_asked")] for k, v in m["timing"].items()]
    s += [table(["system", "utterances to GO_NOW", "seconds to GO_NOW", "utterances to ISOLATE", "questions asked"],
                rows) if rows else "_No timing data._", ""]

    s += ["## Subgroups (under-triage)", ""]
    for name, g in m["subgroups"].items():
        s += [f"**{name}**", "", table(["subgroup", "under-triage (95% CI)", "calls"],
                                       [[k, ci(v), v["n"]] for k, v in g.items() if k != "note"])]
        if "note" in g:
            s += ["", f"_{g['note']}_"]
        s.append("")

    s += ["## Engineering", "",
          table(["system", "unique calls", "latency p50 ms", "latency p95 ms", "code p50 ms", "code p95 ms",
                 "cost / 1000 calls (USD)", "context-limit failures", "failed turns"],
                [[k, v["unique_calls"], fmt(v["latency_ms_p50"], 0), fmt(v["latency_ms_p95"], 0),
                  fmt(v["code_ms_p50"], 1), fmt(v["code_ms_p95"], 1), fmt(v["cost_per_1000_calls_usd"], 4),
                  v["context_limit_failures"], v["failed_turns"]] for k, v in m["engineering"].items()]),
          "", "Latency: client wall clock around each model call (network + inference), one-off model load "
              "excluded, each unique call counted once. Code: rules + Monte Carlo + VOI time on turns served "
              "from cache.", ""]

    s += ["## Sample size", ""]
    ss = m["sample_size"]
    s += [ss["note"] if "note" in ss else
          f"{ss['true_go_now_calls']} true-GO_NOW calls for a 95% CI half-width of {ss['inputs']['half_width']} "
          f"at an expected under-triage rate of {ss['inputs']['p']} (design effect {ss['design_effect']:.2f}).", ""]

    s += ["## Error analysis: every under-triaged call", ""]
    cases = [(k, d) for k, ds in m["under_triage_cases"].items() for d in ds]
    s += [f"- `{k}` · `{d}` → [trace](under_triage/{k}__{d}.json)" for k, d in cases] or ["_None._"]
    (out / "report.md").write_text("\n".join(s) + "\n", encoding="utf-8")
    return out / "report.md"
