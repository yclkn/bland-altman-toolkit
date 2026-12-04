#!/usr/bin/env python3
"""
Bland-Altman Method Agreement Command-Line Toolkit.

Zero-dependency Python 3 standard library script implementing exact
Bland-Altman Limits of Agreement, Bland & Altman (1999) 95% confidence
intervals, paired t-test, paired effect sizes, proportional bias OLS
regression, typical error (SEM), MDC95, ICC(2,1), ICC(3,1), Pearson r,
and difference distribution diagnostics.

Usage:
  python3 bland_altman.py data.csv --col-a 0 --col-b 1
  python3 bland_altman.py --demo --n 24
  python3 bland_altman.py --demo --n 24 --json
"""

import argparse
import csv
import json
import math
import random
import re
import sys

LOA_Z = 1.96
STRICT_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _beta_continued_fraction(a, b, x):
    """Modified Lentz continued fraction for the incomplete beta function."""
    max_iter = 300
    eps = 3e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - (qab * x) / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m

        aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < eps:
            break

    return h


def regularised_beta(x, a, b):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )

    if x < (a + 1.0) / (a + b + 2.0):
        return (front * _beta_continued_fraction(a, b, x)) / a
    return 1.0 - (front * _beta_continued_fraction(b, a, 1.0 - x)) / b


def student_t_two_tailed_p(t_abs, df):
    """Exact two-tailed p-value for a Student-t statistic with df > 0."""
    if not math.isfinite(df) or df <= 0:
        raise ValueError("Degrees of freedom must be a positive finite number.")
    if math.isnan(t_abs):
        raise ValueError("t-statistic must not be NaN.")
    mag = abs(t_abs)
    if mag == 0.0:
        return 1.0
    if not math.isfinite(mag):
        return 0.0

    x = df / (df + mag * mag)
    p = regularised_beta(x, df / 2.0, 0.5)
    return min(1.0, max(0.0, p))


def student_t_quantile(p, df):
    """Exact Student-t quantile accurate to well below 1e-7 for all df >= 1."""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError("Probability p must lie strictly between 0 and 1.")
    if not math.isfinite(df) or df < 1:
        raise ValueError("Degrees of freedom must be at least 1.")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)

    target_two_tailed = 2.0 * (1.0 - p)
    lo = 0.0
    hi = 1.0
    while student_t_two_tailed_p(hi, df) > target_two_tailed:
        lo = hi
        hi *= 2.0
        if hi > 1e12:
            break

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_two_tailed_p(mid, df) > target_two_tailed:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break

    return 0.5 * (lo + hi)


def format_p(p):
    """Format a p-value to 3 decimal places with a '< 0.001' floor."""
    if p is None or math.isnan(p):
        return "N/A"
    if p < 0.001:
        return "< 0.001"
    if p >= 1.0:
        return "1.000"
    return f"{p:.3f}"


def is_numeric_token(token):
    cleaned = token.strip()
    if not STRICT_NUMBER_RE.match(cleaned):
        return False
    return math.isfinite(float(cleaned))


def generate_random_synthetic_pairs(n=24, seed=None):
    """Generate fresh random synthetic paired measurements on demand."""
    if n < 3:
        raise ValueError("Synthetic sample size n must be at least 3.")

    rng = random.Random(seed)
    base_mean = 50.0 + (rng.random() - 0.5) * 10.0
    base_sd = 11.0 + rng.random() * 4.0
    true_bias = 1.2 + (rng.random() - 0.5) * 1.4
    noise_sd = 1.8 + rng.random() * 1.2

    pairs = []
    for _ in range(n):
        true_val = base_mean + base_sd * rng.gauss(0.0, 1.0)
        val_a = round(true_val + 0.5 * true_bias + (noise_sd / math.sqrt(2.0)) * rng.gauss(0.0, 1.0), 2)
        val_b = round(true_val - 0.5 * true_bias + (noise_sd / math.sqrt(2.0)) * rng.gauss(0.0, 1.0), 2)
        pairs.append((val_a, val_b))

    return {
        "pairs": pairs,
        "isSynthetic": True,
        "methodAName": "Method A (synthetic)",
        "methodBName": "Method B (synthetic)",
    }


def _resolve_column(col_spec, header_row, row_len):
    try:
        idx = int(col_spec)
    except ValueError:
        idx = None
    if idx is not None:
        if idx < 0 or idx >= row_len:
            raise ValueError(f"Column index {idx} is out of range for row width {row_len}.")
        return idx
    if header_row is None:
        raise ValueError(f"Column '{col_spec}' was specified by name, but no header row was found.")
    normalised = [cell.strip() for cell in header_row]
    if col_spec in normalised:
        return normalised.index(col_spec)
    raise ValueError(f"Column name '{col_spec}' was not found in header: {normalised}")


def load_pairs_from_csv(filepath, col_a="0", col_b="1", delimiter=None):
    """Load paired numeric columns from a CSV/TSV file."""
    with open(filepath, "r", encoding="utf-8-sig", newline="") as handle:
        raw_text = handle.read()

    if not raw_text.strip():
        raise ValueError("Input file is empty.")

    if delimiter is None:
        first_line = next((line for line in raw_text.splitlines() if line.strip()), "")
        if "\t" in first_line:
            delimiter = "\t"
        elif "," in first_line:
            delimiter = ","
        elif ";" in first_line:
            delimiter = ";"
        else:
            delimiter = None

    rows = []
    if delimiter is None:
        for line in raw_text.splitlines():
            stripped = line.strip()
            if stripped:
                rows.append(stripped.split())
    else:
        reader = csv.reader(raw_text.splitlines(), delimiter=delimiter)
        for row in reader:
            cleaned = [cell.strip() for cell in row]
            while cleaned and cleaned[-1] == "":
                cleaned.pop()
            if cleaned:
                rows.append(cleaned)

    if not rows:
        raise ValueError("No data rows found in input file.")

    first_row = rows[0]
    header_row = None
    data_start = 0

    try:
        probe_a = int(col_a)
        probe_b = int(col_b)
        if probe_a < len(first_row) and probe_b < len(first_row):
            if not (is_numeric_token(first_row[probe_a]) and is_numeric_token(first_row[probe_b])):
                header_row = first_row
                data_start = 1
    except ValueError:
        header_row = first_row
        data_start = 1

    idx_a = _resolve_column(col_a, header_row, len(first_row))
    idx_b = _resolve_column(col_b, header_row, len(first_row))

    method_a_name = header_row[idx_a] if header_row and header_row[idx_a] else "Method A"
    method_b_name = header_row[idx_b] if header_row and header_row[idx_b] else "Method B"

    pairs = []
    for row_num, row in enumerate(rows[data_start:], start=data_start + 1):
        if max(idx_a, idx_b) >= len(row):
            raise ValueError(f"Row {row_num} does not have enough columns.")
        tok_a = row[idx_a]
        tok_b = row[idx_b]
        if not (is_numeric_token(tok_a) and is_numeric_token(tok_b)):
            raise ValueError(
                f"Row {row_num} contains non-numeric values ({tok_a!r}, {tok_b!r})."
            )
        pairs.append((float(tok_a), float(tok_b)))

    if len(pairs) < 3:
        raise ValueError(f"At least 3 valid numeric pairs are required (found {len(pairs)}).")

    return {
        "pairs": pairs,
        "isSynthetic": False,
        "methodAName": method_a_name,
        "methodBName": method_b_name,
    }


def _mean(values):
    return sum(values) / len(values)


def _sample_sd(values, mean_val):
    return math.sqrt(sum((v - mean_val) ** 2 for v in values) / (len(values) - 1))


def analyse_agreement(pairs, method_a_name="Method A", method_b_name="Method B", unit="", is_synthetic=False):
    """Run exact Bland-Altman method agreement analysis on paired measurements."""
    if len(pairs) < 3:
        raise ValueError("At least 3 paired numeric measurements are required for analysis.")

    n = len(pairs)
    a_vals = [float(p[0]) for p in pairs]
    b_vals = [float(p[1]) for p in pairs]
    for i in range(n):
        if not (math.isfinite(a_vals[i]) and math.isfinite(b_vals[i])):
            raise ValueError(f"Pair {i + 1} contains non-finite numeric values.")

    diffs = [a - b for a, b in zip(a_vals, b_vals)]
    means = [0.5 * (a + b) for a, b in zip(a_vals, b_vals)]

    mean_a = _mean(a_vals)
    sd_a = _sample_sd(a_vals, mean_a)
    mean_b = _mean(b_vals)
    sd_b = _sample_sd(b_vals, mean_b)

    bias = _mean(diffs)
    sd_diff = _sample_sd(diffs, bias)

    df = n - 1
    t_crit = student_t_quantile(0.975, df)
    se_bias = sd_diff / math.sqrt(n)
    bias_ci = [bias - t_crit * se_bias, bias + t_crit * se_bias]

    upper_loa = bias + LOA_Z * sd_diff
    lower_loa = bias - LOA_Z * sd_diff
    loa_width = upper_loa - lower_loa

    se_loa = sd_diff * math.sqrt((1.0 / n) + (LOA_Z * LOA_Z) / (2.0 * (n - 1)))
    upper_loa_ci = [upper_loa - t_crit * se_loa, upper_loa + t_crit * se_loa]
    lower_loa_ci = [lower_loa - t_crit * se_loa, lower_loa + t_crit * se_loa]

    if sd_diff == 0.0:
        if bias == 0.0:
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat = math.inf if bias > 0.0 else -math.inf
            p_value = 0.0
    else:
        t_stat = bias / se_bias
        p_value = student_t_two_tailed_p(abs(t_stat), df)

    cohens_dz = bias / sd_diff if sd_diff > 0.0 else 0.0
    hedges_gz = cohens_dz * (1.0 - 3.0 / (4.0 * (n - 1) - 1.0))

    mean_m = _mean(means)
    s_mm = sum((m - mean_m) ** 2 for m in means)
    s_md = sum((m - mean_m) * (d - bias) for m, d in zip(means, diffs))
    s_dd = sum((d - bias) ** 2 for d in diffs)

    prop_df = n - 2
    prop_slope = 0.0
    prop_intercept = bias
    prop_r_squared = 0.0
    prop_t_stat = 0.0
    prop_p_value = 1.0
    prop_significant = False

    if s_mm > 0.0 and s_dd > 0.0:
        prop_slope = s_md / s_mm
        prop_intercept = bias - prop_slope * mean_m
        sse = sum((d - (prop_intercept + prop_slope * m)) ** 2 for m, d in zip(means, diffs))
        prop_r_squared = min(1.0, max(0.0, 1.0 - sse / s_dd))
        se_slope = math.sqrt(max(0.0, sse / prop_df) / s_mm)
        if se_slope == 0.0:
            if abs(prop_slope) > 0.0:
                prop_t_stat = math.inf if prop_slope > 0.0 else -math.inf
                prop_p_value = 0.0
                prop_significant = True
        else:
            prop_t_stat = prop_slope / se_slope
            prop_p_value = student_t_two_tailed_p(abs(prop_t_stat), prop_df)
            prop_significant = prop_p_value < 0.05

    typical_error = sd_diff / math.sqrt(2.0)
    mdc95 = LOA_Z * sd_diff

    s_aa = sum((a - mean_a) ** 2 for a in a_vals)
    s_bb = sum((b - mean_b) ** 2 for b in b_vals)
    s_ab = sum((a - mean_a) * (b - mean_b) for a, b in zip(a_vals, b_vals))
    pearson_r = None
    if s_aa > 0.0 and s_bb > 0.0:
        pearson_r = min(1.0, max(-1.0, s_ab / math.sqrt(s_aa * s_bb)))

    grand_mean = 0.5 * (mean_a + mean_b)
    ss_r = 2.0 * sum((m - grand_mean) ** 2 for m in means)
    ms_r = ss_r / (n - 1)
    ms_c = 0.5 * n * bias * bias
    ms_e = (sd_diff * sd_diff) / 2.0

    denom_21 = ms_r + ms_e + (2.0 / n) * (ms_c - ms_e)
    denom_31 = ms_r + ms_e
    icc_21 = (ms_r - ms_e) / denom_21 if denom_21 != 0.0 else None
    icc_31 = (ms_r - ms_e) / denom_31 if denom_31 != 0.0 else None

    skewness = 0.0
    excess_kurtosis = None
    if sd_diff > 0.0:
        z_vals = [(d - bias) / sd_diff for d in diffs]
        skewness = (n / ((n - 1) * (n - 2))) * sum(z ** 3 for z in z_vals)
        if n >= 4:
            excess_kurtosis = (
                (n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))
            ) * sum(z ** 4 for z in z_vals) - (3.0 * (n - 1) ** 2) / ((n - 2) * (n - 3))

    points = []
    outside_count = 0
    for idx, (a, b, m, d) in enumerate(zip(a_vals, b_vals, means, diffs), start=1):
        outside = sd_diff > 0.0 and (d > upper_loa or d < lower_loa)
        if outside:
            outside_count += 1
        points.append(
            {
                "index": idx,
                "a": a,
                "b": b,
                "mean": m,
                "diff": d,
                "outsideLoA": outside,
            }
        )

    return {
        "n": n,
        "methodAName": method_a_name,
        "methodBName": method_b_name,
        "unit": unit,
        "isSynthetic": bool(is_synthetic),
        "disclaimer": (
            "Random synthetic data generated for demonstration only (not real collected measurements)."
            if is_synthetic
            else "Computed locally from user-provided paired measurements."
        ),
        "meanA": mean_a,
        "sdA": sd_a,
        "meanB": mean_b,
        "sdB": sd_b,
        "bias": bias,
        "sdDiff": sd_diff,
        "tCrit": t_crit,
        "seBias": se_bias,
        "biasCI": bias_ci,
        "upperLoA": upper_loa,
        "lowerLoA": lower_loa,
        "loaWidth": loa_width,
        "seLoA": se_loa,
        "upperLoACI": upper_loa_ci,
        "lowerLoACI": lower_loa_ci,
        "tStat": t_stat,
        "df": df,
        "pValue": p_value,
        "cohensDz": cohens_dz,
        "hedgesGz": hedges_gz,
        "proportionalBias": {
            "slope": prop_slope,
            "intercept": prop_intercept,
            "rSquared": prop_r_squared,
            "tStat": prop_t_stat,
            "df": prop_df,
            "pValue": prop_p_value,
            "significant": prop_significant,
        },
        "typicalError": typical_error,
        "mdc95": mdc95,
        "pearsonR": pearson_r,
        "msR": ms_r,
        "msC": ms_c,
        "msE": ms_e,
        "icc21": icc_21,
        "icc31": icc_31,
        "skewness": skewness,
        "excessKurtosis": excess_kurtosis,
        "smallSampleWarning": n < 15,
        "outsideLoACount": outside_count,
        "outsideLoAPercent": (outside_count / n) * 100.0,
        "points": points,
    }


def _fmt_num(val, decimals=4):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    if isinstance(val, float) and not math.isfinite(val):
        return "Inf" if val > 0 else "-Inf"
    return f"{val:.{decimals}f}"


def _sanitise_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if isinstance(obj, list):
        return [_sanitise_json(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _sanitise_json(v) for k, v in obj.items()}
    return obj


def print_text_report(result):
    unit_suffix = f" {result['unit']}" if result["unit"] else ""
    if result["isSynthetic"]:
        print("=" * 74)
        print("NOTICE: --demo MODE USES RANDOM SYNTHETIC DATA FOR DEMONSTRATION ONLY.")
        print("These numbers are NOT real collected measurements.")
        print("Pass a CSV file path to analyse your own paired measurements.")
        print("=" * 74)

    print(f"Bland-Altman Method Agreement Analysis (n = {result['n']})")
    print(f"Methods: {result['methodAName']} vs {result['methodBName']} (Differences = A - B)")
    print("-" * 74)
    print(f"{result['methodAName']} Mean (SD)      : {_fmt_num(result['meanA'])} ({_fmt_num(result['sdA'])}){unit_suffix}")
    print(f"{result['methodBName']} Mean (SD)      : {_fmt_num(result['meanB'])} ({_fmt_num(result['sdB'])}){unit_suffix}")
    print(
        f"Mean Bias (95% CI)       : {_fmt_num(result['bias'])} "
        f"[{_fmt_num(result['biasCI'][0])}, {_fmt_num(result['biasCI'][1])}]{unit_suffix}"
    )
    print(f"SD of Differences        : {_fmt_num(result['sdDiff'])}{unit_suffix}")
    print(
        f"Upper 95% LoA (95% CI)   : {_fmt_num(result['upperLoA'])} "
        f"[{_fmt_num(result['upperLoACI'][0])}, {_fmt_num(result['upperLoACI'][1])}]{unit_suffix}"
    )
    print(
        f"Lower 95% LoA (95% CI)   : {_fmt_num(result['lowerLoA'])} "
        f"[{_fmt_num(result['lowerLoACI'][0])}, {_fmt_num(result['lowerLoACI'][1])}]{unit_suffix}"
    )
    print(f"LoA Total Width          : {_fmt_num(result['loaWidth'])}{unit_suffix}")
    print(
        f"Paired t-test            : t({result['df']}) = {_fmt_num(result['tStat'])}, "
        f"p = {format_p(result['pValue'])}"
    )
    print(f"Effect Sizes             : Cohen's dz = {_fmt_num(result['cohensDz'])}, Hedges' gz = {_fmt_num(result['hedgesGz'])}")

    pb = result["proportionalBias"]
    pb_flag = "Significant (p < 0.05)" if pb["significant"] else "Not significant"
    print(
        f"Proportional Bias OLS    : slope = {_fmt_num(pb['slope'])}, intercept = {_fmt_num(pb['intercept'])}, "
        f"R^2 = {_fmt_num(pb['rSquared'])}, t({pb['df']}) = {_fmt_num(pb['tStat'])}, p = {format_p(pb['pValue'])} ({pb_flag})"
    )
    print(f"Typical Error (SEM)      : {_fmt_num(result['typicalError'])}{unit_suffix}")
    print(f"MDC95                    : {_fmt_num(result['mdc95'])}{unit_suffix}")
    print(f"ICC(2,1) Abs. Agreement  : {_fmt_num(result['icc21'])}")
    print(f"ICC(3,1) Consistency     : {_fmt_num(result['icc31'])}")
    print(f"Pearson r (not agreement): {_fmt_num(result['pearsonR'])}")
    print(
        f"Difference Distribution  : skewness = {_fmt_num(result['skewness'])}, "
        f"excess kurtosis = {_fmt_num(result['excessKurtosis'])}"
    )
    print(
        f"Pairs Outside 95% LoA    : {result['outsideLoACount']} / {result['n']} "
        f"({result['outsideLoAPercent']:.1f}%)"
    )

    if result["smallSampleWarning"]:
        print("-" * 74)
        print("Warning: Small sample size (n < 15). Interpret LoA confidence intervals cautiously.")

    if result["isSynthetic"]:
        print("=" * 74)
        print("Reminder: Random synthetic demonstration data above (not real data).")
        print("=" * 74)


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Offline Bland-Altman method agreement CLI. "
            "Provide a CSV file with paired numeric columns, or use --demo for random synthetic data."
        )
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="Path to a CSV/TSV/whitespace file containing paired numeric measurements.",
    )
    parser.add_argument(
        "--col-a",
        default="0",
        help="Zero-based column index or header name for Method A (default: 0).",
    )
    parser.add_argument(
        "--col-b",
        default="1",
        help="Zero-based column index or header name for Method B (default: 1).",
    )
    parser.add_argument(
        "--delimiter",
        default=None,
        help="Optional field delimiter (auto-detected if omitted).",
    )
    parser.add_argument(
        "--unit",
        default="",
        help="Optional measurement unit label for report output.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate random synthetic paired measurements for demonstration (not real data).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=24,
        help="Number of random synthetic pairs to generate with --demo (default: 24, min: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for --demo mode.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output instead of formatted text.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.demo and not args.file:
        parser.print_usage(sys.stderr)
        print("Error: Provide a CSV file path or pass --demo to generate random synthetic data.", file=sys.stderr)
        return 2

    if args.demo and args.file:
        print("Error: Choose either an input file or --demo, not both.", file=sys.stderr)
        return 2

    try:
        if args.demo:
            loaded = generate_random_synthetic_pairs(n=args.n, seed=args.seed)
        else:
            loaded = load_pairs_from_csv(
                args.file,
                col_a=args.col_a,
                col_b=args.col_b,
                delimiter=args.delimiter,
            )

        result = analyse_agreement(
            loaded["pairs"],
            method_a_name=loaded["methodAName"],
            method_b_name=loaded["methodBName"],
            unit=args.unit,
            is_synthetic=loaded["isSynthetic"],
        )

        if args.json:
            print(json.dumps(_sanitise_json(result), indent=2))
        else:
            print_text_report(result)
        return 0
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
