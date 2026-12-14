#!/usr/bin/env python3
"""MR report for Mesa ANV cooperative-matrix LSC 2D block load/store.

Runs bench-intel-gemm (vAi naive XMX: SIMD16/32 x colB/rowB) on the MR shapes
with two Vulkan drivers, Jay (baseline) and Jay+2D (the MR), and writes the
three Markdown tables for the MR:

  1. path + accuracy   2D SENDs per matrix (from the Jay ISA), relErr, and
                       whether every variant's C is bit-exact between drivers
  2. latency, Column Major (B transposed, colB)
  3. latency, Row Major (B VNNI, rowB)

Per driver: `--runs` timed runs (median gpu ms), one of them dumping C
(GEMM_DUMP_DIR), and one INTEL_DEBUG=cs run with the shader cache off for
the ISA.

Usage:
  mr_2d_block_report.py --icd-jay <icd.json> --icd-2d <icd.json> [--out DIR]
"""

import argparse
import filecmp
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

# (model / layer, M, N, K)
SHAPES = [
    ("SigLIP fc2", 256, 1152, 4304),
    ("SigLIP fc1", 512, 4304, 1152),
    ("pi0 actionProj", 50, 1024, 32),
    ("pi0 velocityHead", 51, 32, 1024),
    ("Gemma 3 lm head", 1, 262144, 1152),
    ("Gemma 3 down", 512, 1152, 6912),
]

DRIVERS = [("jay", "Jay"), ("jay2d", "Jay+2D")]
SIMDS = [16, 32]
MODES = ["colB", "rowB"]

DEFAULT_BIN = Path(__file__).resolve().parents[4] / "build/Release-icpx/bin/bench-intel-gemm"

# vAi-XMX naive simd16 colB   256   1152   4304 fp16  fp16   ms   gpu_ms   TFLOPS   relErr
RESULT_RE = re.compile(
    r"^vAi-XMX naive simd(\d+) (colB|rowB)\s+(\d+)\s+(\d+)\s+(\d+)\s+\S+\s+\S+\s+"
    r"(\S+)\s+(\S+)\s+\S+\s+(\S+)\s*$")

# Jay ISA comments, e.g. "// wr:1+0, rd:4; load_block2d.ugm.d16.a64"
ISA_KINDS = {
    "A": re.compile(r"load_block2d\.ugm\.d16\.a64"),
    "colB": re.compile(r"load_block2d\.ugm\.d32t\.a64"),
    "rowB": re.compile(r"load_block2d\.ugm\.d16v\.a64"),
    "C": re.compile(r"store_block2d"),
}


def shapes_env():
    return ";".join(f"{m},{n},{k}" for _, m, n, k in SHAPES)


def run_bench(binary, icd, out_file, extra_env):
    env = dict(os.environ)
    env.update({"VK_DRIVER_FILES": icd, "GEMM_BACKENDS": "vAi", "GEMM_SHAPES": shapes_env()})
    env.update(extra_env)
    with open(out_file, "w") as f:
        subprocess.run([str(binary)], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    return out_file.read_text().splitlines()


def parse_results(lines):
    """{(M, N, K, simd, mode): (gpu_ms, rel_err)}"""
    out = {}
    for line in lines:
        m = RESULT_RE.match(line)
        if m:
            simd, mode, M, N, K, _ms, gpu_ms, rel = m.groups()
            out[(int(M), int(N), int(K), int(simd), mode)] = (float(gpu_ms), float(rel))
    return out


def parse_isa(lines):
    """{(M, N, K, simd, mode): {kind: 2D SEND count}}. A variant's ISA precedes its result line."""
    out = {}
    counts = dict.fromkeys(ISA_KINDS, 0)
    for line in lines:
        for kind, rx in ISA_KINDS.items():
            if rx.search(line):
                counts[kind] += 1
        m = RESULT_RE.match(line)
        if m:
            simd, mode, M, N, K = m.groups()[:5]
            out[(int(M), int(N), int(K), int(simd), mode)] = counts
            counts = dict.fromkeys(ISA_KINDS, 0)
    return out


def path_of(isa, key, mode):
    c = isa.get(key)
    if c is None:
        return "?"
    return "/".join("Y" if c[kind] else "N" for kind in ("A", mode, "C"))


def dump_name(simd, mode, M, N, K):
    return f"vAi-XMX_naive_simd{simd}_{mode}_{M}_{N}_{K}.bin"


def fmt_ms(v):
    return f"{v:.4f}" if v is not None else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--icd-jay", required=True, help="Vulkan ICD json of the baseline Mesa build (Jay)")
    ap.add_argument("--icd-2d", required=True, help="Vulkan ICD json of the MR Mesa build (Jay+2D)")
    ap.add_argument("--bin", default=str(DEFAULT_BIN), help="bench-intel-gemm binary")
    ap.add_argument("--runs", type=int, default=3, help="timed runs per driver (median)")
    ap.add_argument("--warmup", type=int, default=5, help="warm-up dispatches per GEMM")
    ap.add_argument("--iters", type=int, default=100, help="timed dispatches per GEMM")
    ap.add_argument("--out", default="mr_2d_block_out", help="output directory")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    icds = {"jay": args.icd_jay, "jay2d": args.icd_2d}

    times = {}   # driver -> key -> [gpu_ms]
    rel = {}     # driver -> key -> relErr
    isa = {}     # driver -> key -> counts
    for drv, label in DRIVERS:
        dump_dir = out / "dump" / drv
        dump_dir.mkdir(parents=True, exist_ok=True)
        times[drv] = {}
        for i in range(args.runs):
            print(f"[{label}] timed run {i + 1}/{args.runs}", file=sys.stderr)
            extra = {"GEMM_WARMUP": str(args.warmup), "GEMM_ITERS": str(args.iters)}
            if i == 0:
                extra["GEMM_DUMP_DIR"] = str(dump_dir)
            res = parse_results(run_bench(args.bin, icds[drv], out / f"{drv}_run{i}.txt", extra))
            for key, (ms, err) in res.items():
                times[drv].setdefault(key, []).append(ms)
                if i == 0:
                    rel.setdefault(drv, {})[key] = err

        print(f"[{label}] ISA run", file=sys.stderr)
        isa[drv] = parse_isa(run_bench(args.bin, icds[drv], out / f"{drv}_isa.txt",
                                       {"GEMM_ITERS": "1", "MESA_SHADER_CACHE_DISABLE": "true",
                                        "INTEL_DEBUG": "cs"}))

    variants = [(s, m) for s in SIMDS for m in MODES]
    md = []

    # 1. path + accuracy
    md.append("### Code path and accuracy\n")
    md.append("| Model / layer | M, N, K | 2D: Column Major (A/B/C) | 2D: Row Major (A/B/C) "
              "| relErr (Jay) | relErr (Jay+2D) | Bit-exact |")
    md.append("|---|---|---|---|---:|---:|---|")
    simd_mismatch = []
    jay_has_2d = []
    for name, M, N, K in SHAPES:
        cols = []
        for mode in MODES:
            p = {s: path_of(isa["jay2d"], (M, N, K, s, mode), mode) for s in SIMDS}
            if p[16] != p[32]:
                simd_mismatch.append(f"{name} {mode}")
                cols.append(" / ".join(f"SIMD{s} {p[s]}" for s in SIMDS))
            else:
                cols.append(p[16])
        for s, mode in variants:
            if any(isa["jay"].get((M, N, K, s, mode), {}).values()):
                jay_has_2d.append(f"{name} SIMD{s} {mode}")

        errs = {drv: [rel.get(drv, {}).get((M, N, K, s, m)) for s, m in variants] for drv, _ in DRIVERS}
        err_txt = {drv: (f"{max(e for e in v if e is not None):.2e}" if any(e is not None for e in v) else "-")
                   for drv, v in errs.items()}

        same = 0
        for s, mode in variants:
            a = out / "dump" / "jay" / dump_name(s, mode, M, N, K)
            b = out / "dump" / "jay2d" / dump_name(s, mode, M, N, K)
            if a.exists() and b.exists() and filecmp.cmp(a, b, shallow=False):
                same += 1
        md.append(f"| {name} | {M}, {N}, {K} | {cols[0]} | {cols[1]} | {err_txt['jay']} | "
                  f"{err_txt['jay2d']} | {same}/{len(variants)} |")
    md.append("")
    md.append("2D: whether the Jay+2D ISA uses an LSC 2D block message for A, B and C "
              "(`load_block2d` d16 / d32t for transposed B / d16v for VNNI B, `store_block2d`); "
              "N is the per-lane fallback." + ("" if simd_mismatch else " Same for SIMD16 and SIMD32."))
    md.append("relErr: max over the SIMD16/32 x Column/Row Major variants. "
              "Bit-exact: variants whose whole C matches between Jay and Jay+2D.")
    if jay_has_2d:
        md.append(f"\n**WARNING**: the Jay baseline ISA has 2D block messages: {', '.join(jay_has_2d)}")
    md.append("")

    # 2, 3. latency per B layout
    for mode, title in (("colB", "Column Major (B transposed)"), ("rowB", "Row Major (B VNNI)")):
        md.append(f"### Latency, {title}\n")
        md.append("| Model / layer | M, N, K | SIMD16 Jay | SIMD16 Jay+2D | Speedup "
                  "| SIMD32 Jay | SIMD32 Jay+2D | Speedup |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for name, M, N, K in SHAPES:
            row = [name, f"{M}, {N}, {K}"]
            for s in SIMDS:
                key = (M, N, K, s, mode)
                j = times["jay"].get(key)
                d = times["jay2d"].get(key)
                jm = statistics.median(j) if j else None
                dm = statistics.median(d) if d else None
                row += [fmt_ms(jm), fmt_ms(dm), f"{jm / dm:.2f}x" if jm and dm else "-"]
            md.append("| " + " | ".join(row) + " |")
        md.append("")
    md.append(f"GPU time in ms (timestamp queries): mean of {args.iters} timed dispatches after "
              f"{args.warmup} warm-up dispatches, median of {args.runs} runs. fp16 A/B/C, fp16 accumulator.")

    report = "\n".join(md) + "\n"
    (out / "report.md").write_text(report)
    print(report)
    print(f"written: {out / 'report.md'}  (raw output and dumps in {out})", file=sys.stderr)


if __name__ == "__main__":
    main()
