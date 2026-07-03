"""Plot residual comparison for Scientific Data submission.
    event_all1.dat col 9 = original residuals (before relocation)
    hypoDD1.reloc col 23 = residuals after hypoDD relocation
    By Wang Changzai 2026
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})


def read_residuals():
    res_orig = []
    with open('event_all1.dat', 'r') as f:
        for line in f:
            codes = line.strip().split()
            if len(codes) >= 9:
                res_orig.append(float(codes[8]))

    res_reloc = []
    with open('hypoDD1_reloc_final_sorted.reloc', 'r') as f:
        for line in f:
            codes = line.strip().split()
            if len(codes) >= 23:
                res_reloc.append(float(codes[22]))

    res_orig = np.array(res_orig)
    res_reloc = np.array(res_reloc)
    res_reloc = res_reloc[np.isfinite(res_reloc)]
    return res_orig, res_reloc


def main():
    res_orig, res_reloc = read_residuals()
    print(f"Original: n={len(res_orig):d}, mean={np.mean(res_orig):.3f}, "
          f"std={np.std(res_orig):.3f}, median={np.median(res_orig):.3f}")
    print(f"Relocated: n={len(res_reloc):d}, mean={np.mean(res_reloc):.3f}, "
          f"std={np.std(res_reloc):.3f}, median={np.median(res_reloc):.3f}")

    fig, ax = plt.subplots(1, 1, figsize=(4.5, 3.2))

    bins = np.linspace(0, 0.5, 51)
    ax.hist(res_orig, bins=bins, alpha=0.5, color='#d62728', edgecolor='white',
            linewidth=0.3, label=f'Before relocation (n={len(res_orig)})',
            density=True)
    ax.hist(res_reloc, bins=bins, alpha=0.7, color='#1f77b4', edgecolor='white',
            linewidth=0.3, label=f'After relocation (n={len(res_reloc)})',
            density=True)

    ax.set_xlabel('RMS residual (s)')
    ax.set_ylabel('Probability density')
    ax.legend(frameon=False, loc='upper right')
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_xlim(0, 0.5)

    plt.tight_layout()
    fig.savefig('fig_residual_comparison.pdf', format='pdf')
    fig.savefig('fig_residual_comparison.png')
    print('\nFigure saved: fig_residual_comparison.pdf  &  fig_residual_comparison.png')


if __name__ == '__main__':
    main()
