"""
Formal descriptive inference on IPEDS Trend Generator completions export.

Research framing (proxies only — IPEDS does not observe student intent):
  - Transfer-oriented proxy: liberal arts/general studies + academic STEM
    (biology, math, physical sciences, engineering excluding engineering tech).
  - Career-oriented proxy: applied STEM (engineering tech + science technicians)
    + health professions.

Outputs: console report, optional UTF-8 full_report.txt (--report), CSV time series.
Optional --plot if matplotlib installed.

No API key required for this workflow. For institution-level regressions or
resource measures, use IPEDS Complete Data Files (CSV) from NCES — see main().
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

YEAR_RE = re.compile(r"^\d{4}-\d{2}$")


def load_trend_table(path: Path) -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_excel(path, sheet_name="TrendGenerator - Table", header=None)
    hdr = raw.iloc[4].tolist()
    body = raw.iloc[5:].copy()
    body.columns = ["year_raw", "inst_cat", "total"] + [str(h) for h in hdr[3:]]
    value_cols = [c for c in body.columns if c not in ("year_raw", "inst_cat", "total")]
    for c in value_cols:
        body[c] = pd.to_numeric(body[c], errors="coerce")
    body["year"] = body["year_raw"].astype(str).str.strip()
    body = body[body["year"].str.match(YEAR_RE)].copy()
    return body, value_cols


def pick_columns(value_cols: list[str], substrings: list[str]) -> list[str]:
    picked: list[str] = []
    for c in value_cols:
        low = c.lower()
        for s in substrings:
            if s.lower() in low:
                picked.append(c)
                break
    return list(dict.fromkeys(picked))


def column_groups(value_cols: list[str]) -> dict[str, list[str]]:
    eng_transfer = [
        c
        for c in value_cols
        if "engineering" in c.lower() and "technologies" not in c.lower()
    ]
    academic_stem = list(
        dict.fromkeys(
            pick_columns(
                value_cols,
                [
                    "Biological and Biomedical",
                    "Mathematics and Statistics",
                    "Physical Sciences",
                ],
            )
            + eng_transfer
        )
    )
    return {
        "liberal_arts": pick_columns(value_cols, ["Liberal Arts and Sciences, General Studies"]),
        "academic_stem": academic_stem,
        "computer": pick_columns(value_cols, ["Computer and Information"]),
        "applied_stem": pick_columns(
            value_cols, ["Engineering Technologies", "Science Technologies"]
        ),
        "health": pick_columns(value_cols, ["Health Professions"]),
    }


def sum_fields(row: pd.Series, cols: list[str]) -> float:
    s = row.reindex(cols)
    return float(pd.to_numeric(s, errors="coerce").fillna(0).sum())


def build_assoc_panel(body: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    groups = column_groups(value_cols)
    mask = body["inst_cat"].str.contains("associate", case=False, na=False)
    sub = body.loc[mask].copy()
    if sub.empty:
        raise ValueError("No row matching associate's / certificates sector.")

    rows = []
    for _, row in sub.iterrows():
        total = float(row["total"])
        liberal = sum_fields(row, groups["liberal_arts"])
        acad = sum_fields(row, groups["academic_stem"])
        comp = sum_fields(row, groups["computer"])
        appl = sum_fields(row, groups["applied_stem"])
        health = sum_fields(row, groups["health"])
        transfer_proxy = liberal + acad
        career_proxy = appl + health
        other = max(total - transfer_proxy - career_proxy, 0.0)
        rows.append(
            {
                "year": row["year"],
                "total_completions": total,
                "liberal_arts": liberal,
                "academic_stem": acad,
                "computer_sciences": comp,
                "applied_stem": appl,
                "health_professions": health,
                "transfer_proxy_count": transfer_proxy,
                "career_proxy_count": career_proxy,
                "other_count": other,
                "share_transfer_proxy": transfer_proxy / total if total else np.nan,
                "share_career_proxy": career_proxy / total if total else np.nan,
                "share_computer": comp / total if total else np.nan,
                "share_academic_stem": acad / total if total else np.nan,
                "share_applied_stem": appl / total if total else np.nan,
                "log_ratio_academic_over_applied": np.log((acad + 1) / (appl + 1)),
            }
        )
    out = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    out["year_start"] = out["year"].str.slice(0, 4).astype(int)
    return out


def trend_test(years: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """OLS slope of y ~ years; returns slope, intercept, p-value for slope (two-sided)."""
    years = years.astype(float)
    slope, intercept, r, p, _ = stats.linregress(years, y)
    return float(slope), float(intercept), float(p)


def homogeneity_chi_square(counts: np.ndarray) -> tuple[float, float, int, int]:
    """
    Chi-square test of homogeneity on a (n_years x n_categories) count matrix.
    Returns chi2, p, dof, min_expected.
    """
    chi2, p, dof, expected = stats.chi2_contingency(counts)
    return float(chi2), float(p), int(dof), float(expected.min())


def herfindahl_from_row(row: pd.Series, value_cols: list[str]) -> float:
    """HHI across CIP families (0,1 scale: sum of squared shares)."""
    t = float(row["total"])
    if not t:
        return np.nan
    vals = pd.to_numeric(row.reindex(value_cols), errors="coerce").fillna(0).to_numpy(dtype=float)
    shares = vals / t
    return float(np.sum(shares**2))


def run(
    excel_path: Path,
    out_csv: Path | None,
    year_min: int | None,
    year_max: int | None,
    do_plot: bool,
    pr: Callable[..., None],
) -> None:
    body, value_cols = load_trend_table(excel_path)
    panel = build_assoc_panel(body, value_cols)

    if year_min is not None:
        panel = panel[panel["year_start"] >= year_min]
    if year_max is not None:
        panel = panel[panel["year_start"] <= year_max]
    panel = panel.reset_index(drop=True)

    years = panel["year_start"].to_numpy()
    pr("=" * 72)
    pr("IPEDS completions - associate/certificate sector (Trend Generator export)")
    pr("Excel:", excel_path.name)
    pr(
        "Years in analysis:",
        panel["year"].iloc[0],
        "->",
        panel["year"].iloc[-1],
        f"({len(panel)} years)",
    )
    pr("")
    pr("Proxy definitions (not student intent):")
    pr("  transfer_proxy = liberal_arts + academic_stem")
    pr("  career_proxy   = applied_stem + health_professions")
    pr("")
    pr("Caveats: CIP redefinitions in 2009-10 and 2019-20; computer sciences are omitted")
    pr("from both proxies (mixed transfer/workforce). National aggregates, not SEs.")
    pr("=" * 72)

    # --- Trend tests on shares ---
    metrics = {
        "share_transfer_proxy": "Share transfer proxy",
        "share_career_proxy": "Share career proxy",
        "share_academic_stem": "Share academic STEM",
        "share_applied_stem": "Share applied STEM",
        "log_ratio_academic_over_applied": "log((academic STEM+1)/(applied STEM+1))",
    }
    pr("\n--- Linear trend vs calendar start-year (OLS; interpret cautiously) ---")
    for col, label in metrics.items():
        y = panel[col].to_numpy(dtype=float)
        slope, intercept, p = trend_test(years, y)
        pr(f"{label}")
        pr(f"  slope per year: {slope:+.6f}   p-value: {p:.4g}")

    # --- Chi-square homogeneity: 3-way split over time ---
    counts = panel[
        ["transfer_proxy_count", "career_proxy_count", "other_count"]
    ].to_numpy(dtype=float)
    chi2, p, dof, min_exp = homogeneity_chi_square(counts)
    pr("\n--- Chi-square test of homogeneity (3 categories x years) ---")
    pr("H0: the distribution across [transfer proxy | career proxy | other] is")
    pr("    identical every year (strong null; large N makes tiny changes significant).")
    p_str = f"{p:.3e}" if p < 1e-6 else f"{p:.4g}"
    pr(f"chi2 = {chi2:.2f}, df = {dof}, p = {p_str}, min expected cell = {min_exp:.1f}")

    # --- Pairwise Spearman: do proxies move together across years? ---
    pr("\n--- Spearman correlation across years (monotonic association) ---")
    cols = ["share_transfer_proxy", "share_career_proxy", "share_academic_stem", "share_applied_stem"]
    sub = panel[cols].astype(float)
    rho = sub.corr(method="spearman")
    pr(rho.round(3).to_string())

    # --- HHI concentration ---
    mask = body["inst_cat"].str.contains("associate", case=False, na=False)
    hhis = []
    for _, row in body.loc[mask].iterrows():
        yr = str(row["year"]).strip()
        if not YEAR_RE.match(yr):
            continue
        ys = int(yr[:4])
        if year_min is not None and ys < year_min:
            continue
        if year_max is not None and ys > year_max:
            continue
        hhis.append({"year": yr, "year_start": ys, "hhi_cip_families": herfindahl_from_row(row, value_cols)})
    hhi_df = pd.DataFrame(hhis).sort_values("year_start")
    slope, _, p_hhi = trend_test(hhi_df["year_start"].to_numpy(), hhi_df["hhi_cip_families"].to_numpy())
    pr("\n--- Field concentration (Herfindahl across CIP families in export) ---")
    pr(
        f"HHI range: {hhi_df['hhi_cip_families'].min():.4f} - {hhi_df['hhi_cip_families'].max():.4f}"
    )
    pr(f"OLS slope per year: {slope:+.6f}   p-value: {p_hhi:.4g}")

    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        panel_out = panel.merge(hhi_df[["year", "hhi_cip_families"]], on="year", how="left")
        panel_out.to_csv(out_csv, index=False)
        pr(f"\nWrote time series: {out_csv}")

    if do_plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            pr("\nmatplotlib not installed; skip --plot")
            return
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(panel["year_start"], panel["share_transfer_proxy"], label="Transfer proxy share")
        ax.plot(panel["year_start"], panel["share_career_proxy"], label="Career proxy share")
        ax.set_xlabel("Academic year start")
        ax.set_ylabel("Share of completions")
        ax.legend()
        ax.set_title("Associate/certificate sector - proxy shares over time")
        fig.tight_layout()
        plot_path = out_csv.with_suffix(".png") if out_csv else excel_path.with_suffix(".png")
        fig.savefig(plot_path, dpi=150)
        pr(f"Wrote plot: {plot_path}")


def main() -> None:
    default_excel = (
        Path(__file__).resolve().parent.parent
        / "TrendGenerator-Table-All-Years-qSubject #4, question #24_ How many degrees_certificates are awarded at postsecondary institutions_-05-10-26 16-03.xlsx"
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--excel", type=Path, default=default_excel, help="Trend Generator xlsx path")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "cc_assoc_completions_timeseries.csv",
        help="CSV path for time series output",
    )
    p.add_argument("--year-min", type=int, default=None, help="e.g. 2011 to limit post-CIP2010 era")
    p.add_argument("--year-max", type=int, default=None)
    p.add_argument("--plot", action="store_true")
    p.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "full_report.txt",
        help="Write full console report to this UTF-8 text file (default: analysis/outputs/full_report.txt)",
    )
    p.add_argument(
        "--no-report",
        action="store_true",
        help="Do not write a text report file (console only)",
    )
    args = p.parse_args()

    if not args.excel.is_file():
        raise SystemExit(f"Excel not found: {args.excel}")

    report_path: Path | None = None if args.no_report else args.report
    report_lines: list[str] = []

    def pr(*parts: object) -> None:
        line = " ".join(str(x) for x in parts)
        print(line)
        if report_path is not None:
            report_lines.append(line)

    run(args.excel, args.out, args.year_min, args.year_max, args.plot, pr=pr)

    pr(
        "\n--- If you need stronger designs (institution FE, resources, causal claims) ---\n"
        "  - IPEDS Complete Data Files (CSV): Completions + 12-month Enrollment + Finance + Staff - "
        "https://nces.ed.gov/ipeds/use-the-data/download-complete-data-files\n"
        "  - No official NCES REST API; downloads are the supported path. R users sometimes use "
        "community helpers (e.g. ripeds) to fetch those CSVs.\n"
        "  - College Scorecard API (free api.data.gov key) adds student-reported earnings/debt but "
        "not fine-grained CIP completions like this table.\n"
        "  - Student intent: Beginning Postsecondary Students (BPS) / NPSAS microdata (restricted; "
        "public tools for tabulations exist on NCES).\n"
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
        print(f"Wrote full report: {report_path}")


if __name__ == "__main__":
    main()
