#!/usr/bin/env python3
#========================================================================
# plot_results.py
#========================================================================
# Reads results.txt and generates the 5 required plots for the PA4
# report. Run from the pa4-sys/build directory:
#
#   python3 ../plot_results.py
#
# Outputs: train_time.pdf, classify_time.pdf, total_time_N.pdf,
#          total_time_M.pdf, accuracy_vs_time.pdf

import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#------------------------------------------------------------------------
# Parser
#------------------------------------------------------------------------

def parse_results(filename):

    vary_N_linear = {}   # N -> {train, classify, total}
    vary_N_binary = {}
    vary_M_linear = {}   # M -> {train, classify, total}
    vary_M_binary = {}
    vary_K_binary = {}   # K -> {train, classify, total}
    linear_ref    = {}

    section      = None
    current_key  = None
    current_type = None

    with open(filename) as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()

        # ---- section headers ----
        if line.startswith("=== VARY N"):
            section = "N"
        elif line.startswith("=== VARY M"):
            section = "M"
        elif line.startswith("=== VARY K"):
            section = "K"
        elif line.startswith("=== LINEAR REFERENCE"):
            section = "LINREF"

        # ---- key detection ----
        m = re.match(r"--- N=(\d+) ---", line)
        if m:
            current_key = int(m.group(1))

        m = re.match(r"--- M=(\d+) ---", line)
        if m:
            current_key = int(m.group(1))

        m = re.match(r"--- K=(\d+) ---", line)
        if m:
            current_key = int(m.group(1))

        # ---- which evaluator ----
        if re.match(r"HRSLinearSearch", line):
            current_type = "linear"
        elif re.match(r"HRSBinarySearch", line):
            current_type = "binary"

        # ---- timing values ----
        m = re.match(r"-\s+training time\s+:\s+([\d.e+\-]+)\s+seconds", line)
        if m:
            _store(section, current_type, current_key,
                   "train", float(m.group(1)),
                   vary_N_linear, vary_N_binary,
                   vary_M_linear, vary_M_binary,
                   vary_K_binary, linear_ref)

        m = re.match(r"-\s+classification time\s+:\s+([\d.e+\-]+)\s+seconds", line)
        if m:
            _store(section, current_type, current_key,
                   "classify", float(m.group(1)),
                   vary_N_linear, vary_N_binary,
                   vary_M_linear, vary_M_binary,
                   vary_K_binary, linear_ref)

        m = re.match(r"-\s+accuracy\s+:\s+([\d.e+\-]+)", line)
        if m:
            _store(section, current_type, current_key,
                   "accuracy", float(m.group(1)),
                   vary_N_linear, vary_N_binary,
                   vary_M_linear, vary_M_binary,
                   vary_K_binary, linear_ref)

    # compute totals
    for d in [vary_N_linear, vary_N_binary,
              vary_M_linear, vary_M_binary, vary_K_binary]:
        for v in d.values():
            if "train" in v and "classify" in v:
                v["total"] = v["train"] + v["classify"]

    if "train" in linear_ref and "classify" in linear_ref:
        linear_ref["total"] = linear_ref["train"] + linear_ref["classify"]

    return (vary_N_linear, vary_N_binary,
            vary_M_linear, vary_M_binary,
            vary_K_binary, linear_ref)


def _store(section, typ, key, field, val,
           vnl, vnb, vml, vmb, vkb, linref):
    if section == "N":
        d = vnl if typ == "linear" else vnb
        if key not in d: d[key] = {}
        d[key][field] = val
    elif section == "M":
        d = vml if typ == "linear" else vmb
        if key not in d: d[key] = {}
        d[key][field] = val
    elif section == "K":
        if key not in vkb: vkb[key] = {}
        vkb[key][field] = val
    elif section == "LINREF":
        linref[field] = val


def sorted_vals(d, field):
    keys = sorted(d.keys())
    vals = [d[k][field] for k in keys if field in d[k]]
    keys = [k for k in keys if field in d[k]]
    return keys, vals


#------------------------------------------------------------------------
# Plotting
#------------------------------------------------------------------------

def main():
    (vary_N_linear, vary_N_binary,
     vary_M_linear, vary_M_binary,
     vary_K_binary, linear_ref) = parse_results("results.txt")

    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})
    ls_color = "tab:blue"
    bs_color = "tab:orange"
    mk       = "o"

    # ----------------------------------------------------------------
    # Plot (a): Training time vs N
    # ----------------------------------------------------------------
    fig, ax = plt.subplots()
    ns, tv = sorted_vals(vary_N_linear, "train")
    ax.plot(ns, tv, color=ls_color, marker=mk, label="HRSLinearSearch")
    ns, tv = sorted_vals(vary_N_binary, "train")
    ax.plot(ns, tv, color=bs_color, marker=mk, label="HRSBinarySearch")
    ax.set_xlabel("N (training size)")
    ax.set_ylabel("Training time [s]")
    ax.set_title("(a) Training Time vs N")
    ax.legend()
    fig.tight_layout()
    fig.savefig("train_time.pdf")
    plt.close(fig)
    print("Saved train_time.pdf")

    # ----------------------------------------------------------------
    # Plot (b): Classification time vs N  (M=200, K=1000)
    # ----------------------------------------------------------------
    fig, ax = plt.subplots()
    ns, cv = sorted_vals(vary_N_linear, "classify")
    ax.plot(ns, cv, color=ls_color, marker=mk, label="HRSLinearSearch")
    ns, cv = sorted_vals(vary_N_binary, "classify")
    ax.plot(ns, cv, color=bs_color, marker=mk, label="HRSBinarySearch")
    ax.set_xlabel("N (training size)")
    ax.set_ylabel("Classification time [s]  (M=200, K=1000)")
    ax.set_title("(b) Classification Time vs N")
    ax.legend()
    fig.tight_layout()
    fig.savefig("classify_time.pdf")
    plt.close(fig)
    print("Saved classify_time.pdf")

    # ----------------------------------------------------------------
    # Plot (c): Total time vs N  (M=200, K=1000)
    # ----------------------------------------------------------------
    fig, ax = plt.subplots()
    ns, tv = sorted_vals(vary_N_linear, "total")
    ax.plot(ns, tv, color=ls_color, marker=mk, label="HRSLinearSearch")
    ns, tv = sorted_vals(vary_N_binary, "total")
    ax.plot(ns, tv, color=bs_color, marker=mk, label="HRSBinarySearch")
    ax.set_xlabel("N (training size)")
    ax.set_ylabel("Total time [s]  (M=200, K=1000)")
    ax.set_title("(c) Total Execution Time vs N")
    ax.legend()

    # annotate break-even point if lines cross
    ns_l, tv_l = sorted_vals(vary_N_linear, "total")
    ns_b, tv_b = sorted_vals(vary_N_binary, "total")
    if set(ns_l) == set(ns_b):
        for i in range(len(ns_l) - 1):
            y_l0, y_l1 = tv_l[i], tv_l[i+1]
            y_b0, y_b1 = tv_b[i], tv_b[i+1]
            if (y_l0 - y_b0) * (y_l1 - y_b1) < 0:
                # linear interpolation of crossover N
                denom = (y_l1 - y_l0) - (y_b1 - y_b0)
                if denom != 0:
                    t = (y_b0 - y_l0) / denom
                    n_cross = ns_l[i] + t * (ns_l[i+1] - ns_l[i])
                    ax.axvline(n_cross, color="gray", linestyle="--", alpha=0.7)
                    ax.text(n_cross, ax.get_ylim()[1] * 0.9,
                            f"break-even\nN≈{int(n_cross)}",
                            ha="center", fontsize=9, color="gray")

    fig.tight_layout()
    fig.savefig("total_time_N.pdf")
    plt.close(fig)
    print("Saved total_time_N.pdf")

    # ----------------------------------------------------------------
    # Plot (d): Total time vs M  (N=6000, K=1000)
    # ----------------------------------------------------------------
    fig, ax = plt.subplots()
    ms, tv = sorted_vals(vary_M_linear, "total")
    ax.plot(ms, tv, color=ls_color, marker=mk, label="HRSLinearSearch")
    ms, tv = sorted_vals(vary_M_binary, "total")
    ax.plot(ms, tv, color=bs_color, marker=mk, label="HRSBinarySearch")
    ax.set_xlabel("M (classification size)")
    ax.set_ylabel("Total time [s]  (N=6000, K=1000)")
    ax.set_title("(d) Total Execution Time vs M")
    ax.legend()
    fig.tight_layout()
    fig.savefig("total_time_M.pdf")
    plt.close(fig)
    print("Saved total_time_M.pdf")

    # ----------------------------------------------------------------
    # Plot (e): Accuracy vs total time  (N=6000, M=200)
    # No accuracy in output — plot total time vs K as a proxy,
    # and note in report that accuracy data was not available.
    # If accuracy lines appear in output later, the parser will
    # pick them up automatically and this plot will use them.
    # ----------------------------------------------------------------
    fig, ax = plt.subplots()

    has_accuracy = (
        "accuracy" in linear_ref and
        any("accuracy" in v for v in vary_K_binary.values())
    )

    if has_accuracy:
        # Full accuracy vs total time plot
        if "total" in linear_ref and "accuracy" in linear_ref:
            ax.scatter(linear_ref["accuracy"], linear_ref["total"],
                       color=ls_color, marker="s", s=100, zorder=5,
                       label="HRSLinearSearch")
            ax.annotate("Linear",
                        (linear_ref["accuracy"], linear_ref["total"]),
                        textcoords="offset points", xytext=(6, 4))

        ks = sorted(vary_K_binary.keys())
        for k in ks:
            v = vary_K_binary[k]
            if "total" in v and "accuracy" in v:
                ax.scatter(v["accuracy"], v["total"],
                           color=bs_color, marker=mk, s=100, zorder=5)
                ax.annotate(f"k={k}", (v["accuracy"], v["total"]),
                            textcoords="offset points", xytext=(6, 4))

        ax.set_xlabel("Accuracy")
        ax.set_ylabel("Total time [s]  (N=6000, M=200)")
        ax.set_title("(e) Accuracy vs Total Execution Time")

    else:
        # Fallback: total time vs K (accuracy not in output)
        ks, tv = sorted_vals(vary_K_binary, "total")
        ax.plot(ks, tv, color=bs_color, marker=mk, label="HRSBinarySearch")
        if "total" in linear_ref:
            ax.axhline(linear_ref["total"], color=ls_color,
                       linestyle="--", label=f"HRSLinearSearch (K=N/A)")
        ax.set_xscale("log")
        ax.set_xlabel("K")
        ax.set_ylabel("Total time [s]  (N=6000, M=200)")
        ax.set_title("(e) Total Execution Time vs K\n"
                     "(accuracy not available in output — see report note)")
        ax.legend()

    fig.tight_layout()
    fig.savefig("accuracy_vs_time.pdf")
    plt.close(fig)
    print("Saved accuracy_vs_time.pdf")

    # ----------------------------------------------------------------
    # Print summary table to console for report
    # ----------------------------------------------------------------
    print("\n=== Summary Table ===")
    print(f"{'N':<8} {'LS Train':>10} {'LS Classify':>13} {'LS Total':>10} "
          f"{'BS Train':>10} {'BS Classify':>13} {'BS Total':>10}")
    ns = sorted(set(list(vary_N_linear.keys()) + list(vary_N_binary.keys())))
    for n in ns:
        ls = vary_N_linear.get(n, {})
        bs = vary_N_binary.get(n, {})
        print(f"{n:<8} "
              f"{ls.get('train',float('nan')):>10.4f} "
              f"{ls.get('classify',float('nan')):>13.4f} "
              f"{ls.get('total',float('nan')):>10.4f} "
              f"{bs.get('train',float('nan')):>10.4f} "
              f"{bs.get('classify',float('nan')):>13.4f} "
              f"{bs.get('total',float('nan')):>10.4f}")


if __name__ == "__main__":
    main()