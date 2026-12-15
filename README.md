# Inverse-Square Cost of Reliable Bit Flips in Autonomous Stochastic Clocks

[Read the manuscript (PDF)](Binary-Clock.pdf) | [Download the source and data (ZIP)](Binary-Clock-Source.zip)

The four-page draft uses REVTeX 4.2. The two vector figures are included, so the paper can be built independently of the Python calculations. The bibliography is in letter.tex. The 100-word significance statement is in significance.txt.

## Reproduction

Run these commands in the repository root or the extracted directory. The tested setup was Python 3.12, NumPy 2.3.5, Matplotlib 3.11.2, and Tectonic 0.17.0 with REVTeX 4.2e.

```
python -m pip install numpy==2.3.5 matplotlib==3.11.2
python reproduce.py
python check_networks.py
tectonic letter.tex
```

A TeX installation with REVTeX 4.2 can also compile the manuscript using two runs of pdflatex. The scripts overwrite the included generated tables and figures. Assertions check the numerical identities. The final digits depend on floating-point libraries.

## Numerical checks

- rings.csv contains exact-model Fourier calculations for 20 system sizes. For m from 2 through 5 the program independently conditions on the Poisson jump count and checks agreement to absolute tolerance 1e-13. Figure 1 uses the 16 larger sizes.
- bounds.csv contains the two comparison curves in Figure 1. The ordinate in the figure includes the squared error factor. The lower column is the squared right side of Eq. (3).
- profiles.csv contains the raw and smoothed predictions in Figure 2 for sites 54 and 162. The labels left and right are in site order.
- networks.csv records 12 seeded networks on two time meshes each. The program uses a 21-term Poisson expansion per step, checks the transition row sums and the splitting identity, and compares trapezoidal estimates with Eqs. (8), (12), and (15). These are numerical checks. The analytical argument does not require a mesh or an ensemble of networks.

Time is measured in sampling intervals. Entropy is in units of the Boltzmann constant. Activity counts all microscopic jumps. All data are model calculations.

## Review status

The human author line, affiliation, and independent scientific review are pending. The manuscript includes the AI contribution disclosure. The comparison with Petkov uses the explicit two-label witness of Theorem 4.1. The related single-signal preprint by Goel is cited for its stated scope. Priority of the single-lag result and the optimal leading coefficient remain open for review.
