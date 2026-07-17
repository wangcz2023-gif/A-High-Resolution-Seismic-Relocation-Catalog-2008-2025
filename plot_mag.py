"""Gutenberg-Richter frequency-magnitude distribution for Scientific Data.
    event_all1.dat: col1=date, col2=time, col6=magnitude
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
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})


def read_magnitudes():
    mags = []
    with open('event_all1.dat', 'r') as f:
        for line in f:
            codes = line.strip().split()
            if len(codes) >= 6:
                mags.append(float(codes[5]))
    return np.array(mags)


def b_value_fit(mags, mc):
    """Fit b-value using MLE (Aki 1965) for M >= Mc."""
    m = mags[mags >= mc]
    if len(m) == 0:
        return np.nan, np.nan
    b = np.log10(np.e) / (np.mean(m) - mc)
    a = np.log10(len(m)) + b * mc
    return a, b


def main():
    mags = read_magnitudes()
    print(f"n={len(mags)}, M range: {mags.min():.1f}–{mags.max():.1f}, mean={np.mean(mags):.2f}")

    # ---- Mc estimation: maximum curvature (MAXC) ----
    mag_bins = np.arange(0.5, 7.6, 0.1)
    mag_centers = (mag_bins[:-1] + mag_bins[1:]) / 2
    counts, _ = np.histogram(mags, bins=mag_bins)
    mc_idx = np.argmax(counts)
    mc = mag_centers[mc_idx]

    # ---- fit b-value for M >= Mc ----
    mc_round = round(mc * 10) / 10
    a, b = b_value_fit(mags, mc_round)
    print(f"Mc (MAXC): {mc_round:.1f}, a={a:.2f}, b={b:.2f}")

    fig, ax = plt.subplots(1, 1, figsize=(4.8, 3.8))

    # non-cumulative (bars)
    mask_cum = mag_centers >= mc_round
    colors = ['#aaaaaa' if x < mc_round else '#1f77b4' for x in mag_centers]
    ax.bar(mag_centers, counts, width=0.1, color=colors, edgecolor='white',
           linewidth=0.3, label='Non-cumulative', zorder=2)

    # cumulative (step)
    cum = np.array([np.sum(mags >= m) for m in mag_centers])
    ax.step(mag_centers, cum, where='mid', color='#d62728', linewidth=1.2,
            label='Cumulative', zorder=3)

    # GR fit line
    m_fit = np.linspace(mc_round, 7.5, 50)
    n_fit = 10 ** (a - b * m_fit)
    ax.plot(m_fit, n_fit, 'k--', linewidth=1.0,
            label=f'GR fit (b = {b:.2f}, Mc = {mc_round:.1f})', zorder=4)

    ax.set_yscale('log')
    ax.set_xlabel('Magnitude')
    ax.set_ylabel('Number of events')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_xlim(0.5, 7.5)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.text(0.02, 0.95,
            f'N = {len(mags)}\na = {a:.2f}, b = {b:.2f}\nMc = {mc_round:.1f}',
            transform=ax.transAxes, fontsize=8, va='top',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    plt.tight_layout()
    fig.savefig('fig_magnitude_fmd.pdf', format='pdf')
    fig.savefig('fig_magnitude_fmd.png')
    print('\nFigure saved: fig_magnitude_fmd.pdf  &  fig_magnitude_fmd.png')


if __name__ == '__main__':
    main()
