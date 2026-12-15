"""Recompute all tables, figures and consistency checks for the binary clock."""
from pathlib import Path
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PI = math.pi
BLUE = "#135985"
ORANGE = "#bb491a"
TEAL = "#00796b"
INK = "#182939"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 9, "mathtext.fontset": "stix",
    "font.family": "DejaVu Sans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "pdf.fonttype": 42,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
})


def lower(error, delta):
    """Dimensionless lower bound on pseudo entropy production."""
    contrast = np.maximum(1 - (2 + 4 * delta) * error, 0)
    speed = PI * contrast**1.5 / (4 * error * np.sqrt(1 + 2 * delta))
    return np.maximum(0, speed - 0.5 / np.sqrt(delta))**2


def certificate(error):
    return lower(error, (error / PI)**(2 / 3))


def ring(m):
    """Exact Fourier formula, summing the two signs of each odd frequency."""
    half = m**3
    activity = m**4
    odd = np.arange(1, half + 1, 2)
    angle = PI * odd / half
    sine2 = np.sin(angle / 2)**2
    weight = 2 / (half**2 * sine2)
    if half % 2:
        weight[-1] /= 2  # Unpaired Nyquist frequency
    assert abs(weight.sum() - 1) < 2e-13
    # Subtract the mean half turn inside the phase to avoid loss of precision.
    phase = half * (np.sin(angle) - angle)
    damping = -2 * activity * sine2
    loss = -np.expm1(damping) + 2 * np.exp(damping) * np.sin(phase / 2)**2
    error = float(weight @ loss) / 2
    entropy = 2 * half * math.atanh(1 / m)
    pseudo = 2 * m**2
    bound = float(certificate(error))
    assert bound <= pseudo <= entropy
    return m, 2 * half, activity, error, entropy, pseudo, bound, error**2 * entropy


def poisson_check(m):
    """Condition on the total jump count. Iterate the biased random walk."""
    half = m**3
    mean = m**4
    p = (1 + 1 / m) / 2
    start = np.zeros(2 * half)
    start[0] = 1
    weight = math.exp(-mean)
    displacement = np.arange(-half, half)
    same = np.abs(displacement) / half
    probability = 0.0
    mass = 0.0
    for k in range(math.ceil(mean + 15 * math.sqrt(mean) + 40)):
        probability += weight * (start @ same)
        mass += weight
        start = p * np.roll(start, 1) + (1 - p) * np.roll(start, -1)
        weight *= mean / (k + 1)
    assert abs(mass - 1) < 1e-13
    return probability


def save_table(name, fields, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def cost_figure(rows):
    errors = np.geomspace(0.001, 0.15, 350)
    bound = certificate(errors)
    overlap = np.sqrt(1 - 2 * errors)
    reflected = 4 * overlap * np.arctanh(overlap)
    save_table("bounds.csv", ["error", "lower", "reflected"], zip(errors, bound, reflected))
    data = np.array(rows)
    fig, ax = plt.subplots(figsize=(3.38, 2.43))
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.2, top=0.96)
    ax.set_xscale("log")
    ax.set_xlim(0.001, 0.16)
    ax.set_ylim(-0.04, 1.63)
    ax.axhline(4 / PI, color=ORANGE, ls="--", lw=0.9)
    ax.axhline(PI**2 / 16, color=BLUE, ls="--", lw=0.9)
    ax.plot(errors, errors**2 * bound, color=BLUE, lw=1.7)
    ax.fill_between(errors, 0, errors**2 * bound, color=BLUE, alpha=0.09)
    ax.plot(errors, errors**2 * reflected, color=TEAL, lw=1.5, ls=":")
    ax.scatter(data[:, 3], data[:, 7], s=14, edgecolors=ORANGE,
               facecolors="white", linewidths=0.95, zorder=4)
    ax.text(0.00135, 1.37, r"Ring   $4/\pi$", color=ORANGE)
    ax.text(0.00135, 0.70, r"Lower limit   $\pi^2/16$", color=BLUE)
    ax.text(0.00135, 0.27, "Excluded", color=BLUE)
    ax.annotate("Midpoint", (0.043, 0.014), (0.012, 0.13), color=TEAL,
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8), fontsize=7)
    ax.set_xlabel(r"Flip error  $\epsilon$")
    ax.set_ylabel(r"Scaled entropy  $\epsilon^2\Sigma$")
    fig.savefig(ROOT / "cost.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def profile_figure(m=6):
    """Propagate the square wave forward and backward at a fixed state."""
    half = m**3
    n = 2 * half
    bit = np.where(np.arange(n) < half, 1.0, -1.0)
    theta = 2 * PI * np.fft.fftfreq(n)
    eigen = -2 * m**4 * np.sin(theta / 2)**2 + 1j * half * np.sin(theta)
    time = np.linspace(-0.5, 0.5, 501)
    delta = (ring(m)[3] / PI)**(2 / 3)
    exponent = np.outer(abs(time), eigen.real) + 1j * np.outer(time, eigen.imag)
    modes = np.exp(exponent) * np.fft.fft(bit)
    u = np.fft.ifft(modes, axis=1).real
    v = np.fft.ifft(modes / (1 - delta * eigen.real), axis=1).real
    sites = [half // 4, 3 * half // 4]
    save_table("profiles.csv", ["time", "u_left", "u_right", "v_left", "v_right"],
               np.column_stack([time, u[:, sites], v[:, sites]]))
    fig, ax = plt.subplots(figsize=(3.38, 1.98))
    fig.subplots_adjust(left=0.155, right=0.95, bottom=0.245, top=0.955)
    ax.axhline(0, color="#b0bbc3", lw=0.65)
    ax.axvline(0, ymin=0.35, color="#b0bbc3", lw=0.65)
    for j, color in zip(sites, (BLUE, ORANGE)):
        ax.plot(time, u[:, j], color=color, lw=1.6, label=rf"$i={j}$")
        ax.plot(time, v[:, j], color=color, ls="--", lw=1.0)
    ax.set(xlim=(-0.5, 0.5), ylim=(-1.1, 1.1), yticks=[-1, 0, 1],
           xticks=[-0.5, -0.25, 0, 0.25, 0.5])
    ax.set_xticklabels(["−0.5", "−0.25", "0", "0.25", "0.5"])
    ax.legend(loc="lower center", fontsize=8, handlelength=1.4)
    ax.set_xlabel(r"Signed time  $s$  (units of $\tau$)")
    ax.set_ylabel("Conditional mean")
    fig.savefig(ROOT / "profiles.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    sizes = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 32, 40, 50, 64, 80, 100, 128]
    rows = [ring(m) for m in sizes]
    for m in (2, 3, 4, 5):
        diff = abs(poisson_check(m) - ring(m)[3])
        print(f"m={m} independent absolute difference {diff:.3e}")
        assert diff < 1e-13
    save_table("rings.csv", ["m", "states", "activity", "error", "entropy", "pseudo",
                             "lower", "scaled_entropy"], rows)
    cost_figure([row for row in rows if row[3] <= 0.15])
    profile_figure()
    print("Largest ring", rows[-1])
    print("Lower bound at 1% error", certificate(0.01))
