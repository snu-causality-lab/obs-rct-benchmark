"""Render the adaptive v1 decisions and descriptive table from the public packet.

Run with Python 3.11+ and matplotlib. No model fitting or new hypothesis tests.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/adaptive_v1"
BUDGETS = (128, 512)
CASES = tuple(f"M{i}" for i in range(11))
POLICIES = {"geometry": "Geometry", "abc3": "ABC3", "abc3_subject": "ABC3 coin",
            "rdesign": "R-Design", "rdesign_zero_offset": "R-Design zero"}
FITS = {"rct_t_ridge": "Ridge", "rct_t_extra_trees": "ExtraTrees",
        "cornet_raw": "CorNet", "tsr_tabpfn_v25": "TSR (common)",
        "abc3_gp": "ABC3 GP", "rdesign_tsr": "TSR (author)"}
SECTIONS = [
    ("Complete procedures  /  vs uniform with the trial-only selector", "complete_procedure", (22, 23)),
    ("Recruitment  /  vs uniform with the same author estimator", "author_estimator", (20, 21)),
    ("Components  /  final estimator fixed", "policy_component", (24, 25)),
    ("Recruitment  /  vs uniform with the same common estimator", "common_estimator", range(20)),
]
COLORS = {"better": "#00766e", "worse": "#b6461e", "unresolved": "#e6ebef"}
INK = "#162e42"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def labels(row):
    alt, ref = row["alternative"], row["reference"]
    kind = row["kind"]
    policy, fit = alt["policy"], alt["estimator"]
    if kind == "policy_component":
        base = {"abc3": "abc3_subject", "rdesign": "rdesign_zero_offset"}[policy]
        label = {"abc3": "ABC3 vs coin", "rdesign": "R-Design vs zero"}[policy]
    else:
        base, label = "uniform", POLICIES[policy]
    ref_fit = "rct_selected" if kind == "complete_procedure" else fit
    require(ref == dict(policy=base, estimator=ref_fit), "Unexpected reference")
    return label, FITS[fit]


def load():
    packet = json.loads((DATA / "comparisons.json").read_text())
    provenance = json.loads((DATA / "provenance.json").read_text())
    require(packet["difference"] == "alternative minus reference" and
            packet["metric"] == "cate_mse" and packet["alpha"] == 0.05 and
            packet["seeds"] == list(range(90000, 90064)) and
            packet["budgets"] == list(BUDGETS), "Unexpected study settings")
    rows = packet["comparisons"]
    require(len(rows) == 26 and provenance["status"] == "passed", "Unexpected study scope")
    total = Counter()
    identities = set()
    for _, kind, indices in SECTIONS:
        for i in indices:
            row = rows[i]
            require((row["comparison_index"], row["kind"]) == (i, kind), f"Row {i}")
            identities.add((kind, *labels(row)))
            conditions = row["conditions"]
            require([(c["case"], c["budget"]) for c in conditions] ==
                    [(case, b) for case in CASES for b in BUDGETS], f"Condition order {i}")
            require([(c["case"], c["budget"]) for c in row["m11"]] ==
                    [("M11", b) for b in BUDGETS], f"M11 order {i}")
            for c in conditions + row["m11"]:
                require(c["pairs_complete"] == c["pairs_requested"] == 64 and
                        c["pairs_failed"] == c["pairs_missing"] == 0, f"Coverage {i}")
            for c in conditions:
                expected = "unresolved"
                if c["p_holm"] <= packet["alpha"]:
                    expected = "better" if c["mean_delta"] < 0 else "worse"
                require(expected == c["decision"], f"Decision {i}")
            counts = Counter(c["decision"] for c in conditions)
            require(counts == Counter(row["decision_counts"]), f"Counts {i}")
            total.update(counts)
    require(len(identities) == 26 and total == Counter(provenance["decision_counts"]),
            "Duplicate row or inconsistent decisions")
    return rows


def draw(rows):
    width, height = 504, 414
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, value, size=7.6, bold=False, center=False, color=INK):
        ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                va="center", ha="center" if center else "left")

    def mark(x, y, decision):
        ax.add_patch(Rectangle((x-6.25, y-5.05), 12.5, 10.1, fc=COLORS[decision], ec="none"))
        if decision != "unresolved":
            d = 1 if decision == "better" else -1
            ax.add_patch(Polygon([(x-3, y-2*d), (x+3, y-2*d), (x, y+2.7*d)], fc="white"))

    for x, key, meaning in [(10, "better", "Lower MSE"), (97, "worse", "Higher MSE"),
                            (186, "unresolved", "Unresolved")]:
        mark(x, 7, key)
        text(x+10, 7, meaning, 8, True)
    text(318, 7, "Holm correction within each row", 8, color="#425b6c")
    text(4, 34, "ID", 7, True)
    text(21, 34, "Policy", 7.5, True)
    text(102, 34, "Final fit", 7.5, True)
    starts = (185, 352)
    for start, b in zip(starts, BUDGETS):
        text(start+69, 22, f"{b} outcomes", 8.4, True, True)
        for m, case in enumerate(CASES):
            text(start+13.8*m, 34, case, 6.8, False, True)
    y = 40
    for group, kind, indices in SECTIONS:
        ax.add_patch(Rectangle((1, y), 502, 13.4, fc="#dce6ec", ec="none"))
        text(4, y+6.7, group, 7.7, True)
        y += 14.7
        for n, i in enumerate(indices):
            if kind == "common_estimator" and n and n % 4 == 0:
                y += 2.5
            row = rows[i]
            policy, fit = labels(row)
            cy = y + 5.6
            text(8, cy, str(i), 7, False, True, "#486275")
            text(21, cy, policy)
            text(102, cy, fit)
            for j, c in enumerate(row["conditions"]):
                mark(starts[j % 2]+13.8*(j//2), cy, c["decision"])
            y += 11.6
    return fig


def appendix(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for _, _, ids in SECTIONS:
        if lines:
            lines.append(r"\midrule")
        for i in ids:
            row = rows[i]
            cells = [str(i), *labels(row)]
            for c in row["m11"]:
                values = [c[k+"_delta"] for k in ("q1", "median", "q3")]
                require(values == sorted(values), "M11 quartile order")
                cells.extend(f"${v:+.4f}$" for v in values)
            lines.append(" & ".join(cells) + r" \\")
    (directory / "m11.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path, default=ROOT / "docs/figures/adaptive_v1.svg")
    parser.add_argument("--manuscript-dir", type=Path)
    args = parser.parse_args()
    rows = load()
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "adaptive-v1",
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = draw(rows)
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.svg, metadata={"Date": None, "Title": "Adaptive v1 CATE MSE decisions"})
        # Preserve SVG line breaks inside path data while dropping trailing spaces.
        args.svg.write_text("".join(line.rstrip() + "\n" for line in args.svg.read_text().splitlines()))
        if args.manuscript_dir:
            directory = args.manuscript_dir
            appendix(rows, directory)
            fig.savefig(directory / "adaptive_matrix.pdf", metadata={"CreationDate": None})
            sources = [DATA / "comparisons.json", DATA / "provenance.json", Path(__file__).resolve()]
            records = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                       for p in sources}
            (directory / "inputs.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
