"""
Measure test coverage for F→P and P→F flip cases.

For each F→P case, run the mutated solution (which passes) under coverage.py.
For each P→F case, run the original solution (which passes) under coverage.py.
Then compare: if F→P coverage << P→F coverage, the test suite may be too weak
to catch incorrect F→P solutions (false positives). Similar coverage argues the
flips are real, not an artifact of test quality.

Usage:
    python measure_f2p_coverage.py [--models MODEL [MODEL ...]] [--datasets DATASET [DATASET ...]]
                                   [--output coverage_f2p.json] [--lcb-only]

Datasets supported: HumanEval, mbpp, livecodebench
Mutation types: LV, US, SF (all present in inference_results/)
"""

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

INFERENCE_DIR = Path(__file__).parent / "inference_results"

# Maps a (model_slug, dataset_base) pair to the file path of the *original* results
ORIG_DATASET_NAMES = {
    "humaneval": "HumanEval",
    "mbpp": "mbpp",
    "livecodebench": "livecodebench_public",
}

# Known mutation result file patterns per dataset
MUTATION_FILE_PATTERNS = {
    "humaneval": [
        "humanEval_lv_with_tests",
        "humanEval_SF_with_tests",
        "HumanEval_US_with_tests",
    ],
    "mbpp": [
        "mbpp_LV_with_tests",
        "mbpp_SF_with_tests",
        "mbpp_US_with_tests",
    ],
    "livecodebench": [
        "livecodebench_LV_with_tests",
        "livecodebench_SF_with_tests",
        "livecodebench_US_with_tests",
    ],
}


def find_model_subdirs():
    """Return a list of (model_slug, subdir_path) for each inference subdirectory."""
    subdirs = []
    for d in INFERENCE_DIR.iterdir():
        if d.is_dir() and d.name not in ("lv_fname_experiment", "lv_function_renamed", "mid"):
            subdirs.append(d)
    return subdirs


def find_result_pairs(model_dirs=None, dataset_filter=None):
    """
    Yield (orig_path, mut_path, dataset_key, mutation_label, model_label) for every
    (original, mutated) result file pair found on disk.
    """
    if model_dirs is None:
        model_dirs = find_model_subdirs()

    for subdir in model_dirs:
        for orig_file in subdir.glob("*.json"):
            stem = orig_file.stem  # e.g. "gpt-5-mini__HumanEval"
            if "__" not in stem:
                continue
            model_slug, dataset_part = stem.split("__", 1)

            # Identify which dataset this is the *original* for
            for ds_key, orig_suffix in ORIG_DATASET_NAMES.items():
                if dataset_part.lower() == orig_suffix.lower():
                    # Found an original file — look for each mutation variant
                    if dataset_filter and ds_key not in dataset_filter:
                        continue
                    for mut_name in MUTATION_FILE_PATTERNS[ds_key]:
                        mut_path = subdir / f"{model_slug}__{mut_name}.json"
                        if mut_path.exists():
                            yield (orig_file, mut_path, ds_key, mut_name, f"{subdir.name}/{model_slug}")
                    break


# ---------------------------------------------------------------------------
# F→P identification
# ---------------------------------------------------------------------------

def load_pass_map(path: Path) -> dict:
    """Return {task_id: bool} from a result JSON file."""
    with open(path) as f:
        data = json.load(f)
    result = {}
    for r in data:
        tid = str(r["task_id"])
        result[tid] = bool(r.get("Pass@1", False))
    return result


def find_f2p_cases(orig_path: Path, mut_path: Path) -> list[dict]:
    """Return list of mutated-result dicts for F→P cases (fail orig, pass mut)."""
    orig_pass = load_pass_map(orig_path)

    with open(mut_path) as f:
        mut_data = json.load(f)

    f2p = []
    for r in mut_data:
        tid = str(r["task_id"])
        if not orig_pass.get(tid, True) and r.get("Pass@1", False):
            f2p.append(r)
    return f2p


def find_p2f_cases(orig_path: Path, mut_path: Path) -> list[dict]:
    """Return list of original-result dicts for P→F cases (pass orig, fail mut).

    We return the *original* result record so we can measure coverage of the
    solution that actually passes (the original one).
    """
    with open(orig_path) as f:
        orig_data = json.load(f)
    orig_by_id = {str(r["task_id"]): r for r in orig_data}

    with open(mut_path) as f:
        mut_data = json.load(f)

    p2f = []
    for r in mut_data:
        tid = str(r["task_id"])
        orig_r = orig_by_id.get(tid)
        if orig_r and orig_r.get("Pass@1", False) and not r.get("Pass@1", False):
            p2f.append(orig_r)
    return p2f


# ---------------------------------------------------------------------------
# Coverage measurement helpers
# ---------------------------------------------------------------------------

def run_with_coverage(script_path: str, cov_data_file: str,
                      stdin_text: str = None, append: bool = False,
                      timeout: int = 10,
                      include: str = None) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, "-m", "coverage", "run",
        "--branch",
        f"--data-file={cov_data_file}",
    ]
    if include:
        cmd += [f"--include={include}"]
    if append:
        cmd.append("--append")
    cmd.append(script_path)

    return subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def get_coverage_stats(script_path: str, cov_data_file: str) -> dict:
    """Run coverage json report and extract stats for script_path."""
    result = subprocess.run(
        [sys.executable, "-m", "coverage", "json",
         f"--data-file={cov_data_file}",
         "-o", "/dev/stdout", "--quiet"],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode != 0:
        return {"error": result.stderr.strip()}

    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"error": "bad json from coverage report"}

    # coverage json keys files by absolute path
    for fpath, fdata in report.get("files", {}).items():
        if os.path.basename(fpath) == os.path.basename(script_path):
            summary = fdata.get("summary", {})
            return {
                "covered_lines": summary.get("covered_lines", 0),
                "num_statements": summary.get("num_statements", 0),
                "missing_lines": summary.get("missing_lines", 0),
                "line_rate": summary.get("percent_covered", 0.0),
                "covered_branches": summary.get("covered_branches", 0),
                "num_branches": summary.get("num_branches", 0),
                "branch_rate": (
                    summary["covered_branches"] / summary["num_branches"] * 100
                    if summary.get("num_branches", 0) > 0 else None
                ),
                "missing_lines_list": fdata.get("missing_lines", []),
            }
    return {"error": "file not found in coverage report"}


# ---------------------------------------------------------------------------
# Dataset-specific test harness builders
# ---------------------------------------------------------------------------

def _mbpp_check_harness(test_list: list[str], func_name: str) -> str:
    """Build a check(candidate) harness from MBPP test_list assertions."""
    lines = [ln.lstrip() for ln in test_list if ln.lstrip().startswith("assert")]
    body = ["def check(candidate):", "    passed = 0"]
    for ln in lines:
        rewritten = re.sub(rf"\b{re.escape(func_name)}\s*\(", "candidate(", ln, count=1)
        body += [
            "    try:",
            f"        assert {rewritten[len('assert '):]}",
            "        passed += 1",
            "    except AssertionError:",
            "        pass",
        ]
    body.append("    return passed")
    return "\n".join(body)


_RUNNER_TEMPLATE = """\
import importlib.util as _ilu
import sys as _sys

_spec = _ilu.spec_from_file_location("_solution", {sol_path!r})
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Bring solution symbols into scope for the check harness
globals().update({{k: v for k, v in vars(_mod).items() if not k.startswith('__')}})

{harness}

# Dynamic function lookup (mirrors evaluator logic)
_ep = {ep!r}
_fn = getattr(_mod, _ep, None)
if not callable(_fn):
    for _k in dir(_mod):
        if _k.lower() == _ep.lower():
            _v = getattr(_mod, _k)
            if callable(_v):
                _fn = _v
                break
if not callable(_fn):
    _fn = next(
        (getattr(_mod, k) for k in dir(_mod)
         if callable(getattr(_mod, k)) and not k.startswith('_') and k not in ('check', 'METADATA')),
        None,
    )
if _fn is not None:
    check(_fn)
"""


def measure_function_test_coverage(case: dict, dataset: str, tmpdir: str) -> dict:
    """
    Measure coverage for HumanEval or MBPP using a two-file setup:
    solution.py (the generated code) + runner.py (harness).
    Coverage is measured only for solution.py via --include.
    """
    code = case.get("GeneratedCode", "")
    if not code:
        return {"skipped": "no GeneratedCode"}

    if dataset == "humaneval":
        test_code = case.get("test", "")
        entry_point = case.get("entry_point", "")
        if not test_code or not entry_point:
            return {"skipped": "missing test or entry_point"}
        harness = test_code.strip()

    elif dataset == "mbpp":
        test_list = case.get("test_list", [])
        if not test_list:
            return {"skipped": "empty test_list"}
        m = re.match(r"\s*assert\s+(\w+)\s*\(", test_list[0])
        entry_point = m.group(1) if m else "solution"
        harness = _mbpp_check_harness(test_list, entry_point)

    else:
        return {"skipped": f"unknown dataset {dataset}"}

    sol_path = os.path.join(tmpdir, "solution.py")
    runner_path = os.path.join(tmpdir, "runner.py")
    cov_path = os.path.join(tmpdir, ".coverage")

    with open(sol_path, "w") as f:
        f.write(code)
    with open(runner_path, "w") as f:
        f.write(_RUNNER_TEMPLATE.format(
            sol_path=sol_path, harness=harness, ep=entry_point))

    try:
        proc = run_with_coverage(runner_path, cov_path,
                                 include=sol_path, timeout=15)
    except subprocess.TimeoutExpired:
        return {"skipped": "timeout"}

    if proc.returncode != 0:
        return {"skipped": f"execution error: {proc.stderr[:200]}"}

    stats = get_coverage_stats(sol_path, cov_path)
    stats["n_tests"] = case.get("n_Tests", len(case.get("test_list", [])))
    stats["code_lines"] = len([l for l in code.splitlines() if l.strip()])
    return stats


def measure_lcb_coverage(case: dict, tmpdir: str) -> dict:
    """
    Measure coverage for LCB (stdin/stdout competitive programming style).
    Runs the solution once per test input with --append to accumulate coverage.
    """
    code = case.get("GeneratedCode", "")
    if not code:
        return {"skipped": "no GeneratedCode"}

    raw_test = case.get("test", "")
    if isinstance(raw_test, str):
        try:
            tests = json.loads(raw_test)
        except (json.JSONDecodeError, ValueError):
            return {"skipped": "cannot parse test field"}
    else:
        tests = raw_test

    if not tests:
        return {"skipped": "no tests"}

    # Both "stdin" and "functional" test types are evaluated the same way:
    # pipe the input field to the script's stdin and compare stdout.
    if not tests:
        return {"skipped": "no tests"}

    script_path = os.path.join(tmpdir, "solution.py")
    cov_path = os.path.join(tmpdir, ".coverage")

    with open(script_path, "w") as f:
        f.write(code)

    any_ran = False
    for i, t in enumerate(tests):
        try:
            proc = run_with_coverage(
                script_path, cov_path,
                stdin_text=t.get("input", ""),
                append=(i > 0),
                timeout=10,
            )
            if proc.returncode == 0:
                any_ran = True
        except subprocess.TimeoutExpired:
            continue

    if not any_ran:
        return {"skipped": "all test runs failed or timed out"}

    stats = get_coverage_stats(script_path, cov_path)
    stats["n_tests"] = len(tests)
    stats["code_lines"] = len([l for l in code.splitlines() if l.strip()])
    return stats


def measure_coverage(case: dict, dataset: str) -> dict:
    """Top-level dispatcher: measure coverage for one F→P case."""
    with tempfile.TemporaryDirectory() as tmpdir:
        if dataset in ("humaneval", "mbpp"):
            return measure_function_test_coverage(case, dataset, tmpdir)
        elif dataset == "livecodebench":
            return measure_lcb_coverage(case, tmpdir)
        else:
            return {"skipped": f"unsupported dataset {dataset}"}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def summarize(results: list[dict]) -> dict:
    valid = [r for r in results if "line_rate" in r and "skipped" not in r and "error" not in r]
    if not valid:
        return {"n_valid": 0}

    line_rates = [r["line_rate"] for r in valid]
    branch_rates = [r["branch_rate"] for r in valid if r.get("branch_rate") is not None]

    return {
        "n_total": len(results),
        "n_valid": len(valid),
        "n_skipped": len([r for r in results if "skipped" in r]),
        "n_error": len([r for r in results if "error" in r and "skipped" not in r]),
        "mean_line_coverage_pct": sum(line_rates) / len(line_rates),
        "median_line_coverage_pct": sorted(line_rates)[len(line_rates) // 2],
        "pct_fully_covered": sum(1 for x in line_rates if x >= 100) / len(line_rates) * 100,
        "pct_below_80": sum(1 for x in line_rates if x < 80) / len(line_rates) * 100,
        "pct_below_50": sum(1 for x in line_rates if x < 50) / len(line_rates) * 100,
        "mean_branch_coverage_pct": sum(branch_rates) / len(branch_rates) if branch_rates else None,
    }


def print_comparison(f2p_cov: list[dict], p2f_cov: list[dict]):
    """Print a side-by-side coverage comparison of F→P vs P→F groups."""
    s_f2p = summarize(f2p_cov)
    s_p2f = summarize(p2f_cov)

    def fmt(v, spec=".1f"):
        return format(v, spec) if isinstance(v, (int, float)) else "N/A"

    print(f"\n{'='*65}")
    print(f"{'COVERAGE COMPARISON':^65}")
    print(f"{'='*65}")
    print(f"{'Metric':<35} {'F→P':>12} {'P→F':>12}")
    print(f"{'-'*65}")
    print(f"{'N cases (valid)':35} {s_f2p.get('n_valid', 0):>12} {s_p2f.get('n_valid', 0):>12}")
    print(f"{'Mean line coverage (%)':35} {fmt(s_f2p.get('mean_line_coverage_pct')):>12} {fmt(s_p2f.get('mean_line_coverage_pct')):>12}")
    print(f"{'Median line coverage (%)':35} {fmt(s_f2p.get('median_line_coverage_pct')):>12} {fmt(s_p2f.get('median_line_coverage_pct')):>12}")
    print(f"{'Mean branch coverage (%)':35} {fmt(s_f2p.get('mean_branch_coverage_pct')):>12} {fmt(s_p2f.get('mean_branch_coverage_pct')):>12}")
    print(f"{'Fully covered (100%) (%)':35} {fmt(s_f2p.get('pct_fully_covered')):>12} {fmt(s_p2f.get('pct_fully_covered')):>12}")
    print(f"{'Below 80% coverage (%)':35} {fmt(s_f2p.get('pct_below_80')):>12} {fmt(s_p2f.get('pct_below_80')):>12}")
    print(f"{'Below 50% coverage (%)':35} {fmt(s_f2p.get('pct_below_50')):>12} {fmt(s_p2f.get('pct_below_50')):>12}")
    print(f"{'='*65}")

    mlc_f2p = s_f2p.get('mean_line_coverage_pct')
    mlc_p2f = s_p2f.get('mean_line_coverage_pct')
    if mlc_f2p is not None and mlc_p2f is not None:
        delta = mlc_f2p - mlc_p2f
        direction = "higher" if delta > 0 else "lower"
        print(f"\nInterpretation: F→P mean line coverage is {abs(delta):.1f}pp {direction} than P→F.")
        if delta >= -5:
            print("Coverage is comparable — test quality is unlikely to explain the F→P flips.")
        else:
            print("F→P coverage is notably lower — some F→P passes may reflect under-tested code paths.")


def main():
    parser = argparse.ArgumentParser(
        description="Measure and compare coverage of F→P vs P→F solutions")
    parser.add_argument("--models", nargs="*", help="Filter to specific model subdir names")
    parser.add_argument("--datasets", nargs="*",
                        choices=["humaneval", "mbpp", "livecodebench"],
                        help="Filter to specific datasets")
    parser.add_argument("--output", default="coverage_f2p.json",
                        help="Output JSON file path")
    parser.add_argument("--lcb-only", action="store_true",
                        help="Shorthand for --datasets livecodebench")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.lcb_only:
        dataset_filter = {"livecodebench"}
    else:
        dataset_filter = set(args.datasets) if args.datasets else None

    all_subdirs = find_model_subdirs()
    if args.models:
        all_subdirs = [d for d in all_subdirs if d.name in args.models]

    from collections import defaultdict
    all_f2p: list[dict] = []
    all_p2f: list[dict] = []
    groups_f2p: dict = defaultdict(list)
    groups_p2f: dict = defaultdict(list)

    for orig_path, mut_path, ds_key, mut_name, model_label in find_result_pairs(all_subdirs, dataset_filter):
        f2p_cases = find_f2p_cases(orig_path, mut_path)
        p2f_cases = find_p2f_cases(orig_path, mut_path)

        if not f2p_cases and not p2f_cases:
            continue

        print(f"\n[{model_label}] {ds_key}/{mut_name}: "
              f"{len(f2p_cases)} F→P, {len(p2f_cases)} P→F cases")

        group_key = f"{ds_key}/{mut_name}"

        for flip_type, cases in [("F2P", f2p_cases), ("P2F", p2f_cases)]:
            dest = all_f2p if flip_type == "F2P" else all_p2f
            grp_dest = groups_f2p if flip_type == "F2P" else groups_p2f
            label = "F→P" if flip_type == "F2P" else "P→F"

            batch_results = []
            for case in cases:
                cov = measure_coverage(case, ds_key)
                entry = {
                    "task_id": case["task_id"],
                    "model": model_label,
                    "dataset": ds_key,
                    "mutation": mut_name,
                    "flip": flip_type,
                    "coverage": cov,
                }
                batch_results.append(entry)
                dest.append(entry)
                grp_dest[group_key].append(cov)

                if args.verbose:
                    status = (f"{cov.get('line_rate', '?'):.1f}% line" if "line_rate" in cov
                              else f"skipped: {cov.get('skipped', cov.get('error', '?'))}")
                    print(f"  [{label}] {case['task_id']}: {status}")

            if batch_results:
                s = summarize([e["coverage"] for e in batch_results])
                mlc = s.get('mean_line_coverage_pct')
                print(f"  {label}: mean_line_cov={mlc:.1f}%  n_valid={s.get('n_valid')}"
                      if mlc is not None else f"  {label}: no valid coverage results")

    # Overall comparison
    print_comparison([e["coverage"] for e in all_f2p],
                     [e["coverage"] for e in all_p2f])

    # Per-mutation-group comparison
    all_group_keys = sorted(set(list(groups_f2p.keys()) + list(groups_p2f.keys())))
    if len(all_group_keys) > 1:
        print(f"\n{'Per-group comparison':^65}")
        for key in all_group_keys:
            s_f = summarize(groups_f2p.get(key, []))
            s_p = summarize(groups_p2f.get(key, []))
            print(f"  {key}: F→P={s_f.get('mean_line_coverage_pct', float('nan')):.1f}%"
                  f" (n={s_f.get('n_valid',0)})  "
                  f"P→F={s_p.get('mean_line_coverage_pct', float('nan')):.1f}%"
                  f" (n={s_p.get('n_valid',0)})")

    output = {
        "f2p_summary": summarize([e["coverage"] for e in all_f2p]),
        "p2f_summary": summarize([e["coverage"] for e in all_p2f]),
        "by_group": {
            key: {
                "f2p": summarize(groups_f2p.get(key, [])),
                "p2f": summarize(groups_p2f.get(key, [])),
            }
            for key in all_group_keys
        },
        "cases": all_f2p + all_p2f,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
