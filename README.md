[![CI](https://github.com/SShuddho/decaymc/actions/workflows/ci.yml/badge.svg)](https://github.com/SShuddho/decaymc/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

# LINACLab

LINACLab is a compact research-oriented framework for relativistic charged-particle tracking and linear beam optics.  
It is designed to emphasize **physical transparency**, **numerical interpretability**, and **consistency between particle tracking and matrix optics**, rather than production-scale accelerator simulation.

The repository accompanies a technical report and a set of self-contained Jupyter notebooks that document the physics, numerical methods, and validation studies.

---

## Scope and Philosophy

LINACLab is intentionally minimal.

- Equations of motion are implemented directly in (**r**, **p**) phase space.
- Numerical integration choices are explicit and physically motivated.
- Linear optics is derived from the relativistic Hamiltonian under controlled approximations.
- Beam-level quantities are reconstructed from particle ensembles rather than assumed.

The framework is **not** intended to replace established accelerator simulation codes.  
Instead, it serves as a transparent platform for:
- studying numerical integrators,
- validating linear optics assumptions,
- developing diagnostics and inference workflows,
- and educational or methodological research.

---

## Repository Structure

```
linaclab/
├── src/ # Core library (linaclab.py)
├── notebooks/ # Physics notebooks (HTML, PDF, IPython)
├── figures/ # Key figures exported from notebooks
├── report/ # Standalone technical report
│ ├── report.tex
│ ├── report.pdf
│ ├── figures/
│ └── scripts/
│ └── make_figures.py
├── CITATION.cff
├── LICENSE
├── requirements.txt
└── README.md
```


---

## Core Features

### Particle Tracking
- Relativistic equations of motion in external electromagnetic fields
- Relativistic Boris pusher (default for magnetic motion)
- Fourth-order Runge–Kutta (RK4) for reference and convergence studies
- Explicit separation between field definition and integrator

### Beam Moments and Diagnostics
- RMS beam size, emittance, and covariance extraction
- Twiss parameter reconstruction from second moments
- Phase-space visualization and validation plots

### Linear Optics
- Drift and quadrupole transfer matrices derived from the relativistic Hamiltonian
- Matched and mismatched Twiss solutions
- Covariance propagation using matrix optics
- Direct comparison between matrix predictions and particle tracking

### Minimal RF Model
- Thin-gap longitudinal momentum kicks
- Phase-dependent mean energy modulation
- Demonstrates integration of longitudinal effects without full cavity modeling

---

## Notebooks Overview

The project is documented through three main notebooks:

### 1. Tracking and Numerical Validation
- Helical motion in uniform magnetic fields
- Energy conservation in purely magnetic systems
- Comparison of Boris and RK4 integrators
- Convergence studies in uniform electric acceleration

### 2. Beam and Lattice Studies
- Matched periodic FODO envelopes
- Envelope beating from mismatched Twiss parameters
- Consistency between matrix optics and particle tracking
- Minimal RF energy-gain model

### 3. Hamiltonian and Optics Foundations
- Hamiltonian formulation of charged-particle motion
- Canonical structure and approximations
- Derivation of linear transport maps
- Interpretation of standard optics assumptions

Each notebook is provided as:
- `.ipynb` (interactive),
- `.html` (static),
- `.pdf` (archival).

---

## Technical Report

The `report/` directory contains a self-contained LaTeX report that:

- formalizes the physics and numerical methods,
- presents all validation figures generated from code,
- discusses limitations and future extensions,
- and serves as a standalone technical document.

All report figures are generated programmatically via:

```bash
cd report
python scripts/make_figures.py
```

---

## Installation

The project requires only a small scientific Python stack.
```
pip install -r requirements.txt
```

### Required versions:
```
Python ≥ 3.10
NumPy
Matplotlib
JupyterLab (for notebooks)
No compiled extensions or external accelerator codes are required.
```

---

## Intended Use

LINACLab is suitable for:

- methodological studies in beam dynamics,
- validation of numerical integrators,
- pedagogical demonstrations in accelerator physics,
- small research projects focused on linear optics and tracking consistency.

It is not intended for:

- high-intensity beam simulations,
- collective effects (space charge, wakefields),
- realistic RF cavity modeling,
- production accelerator design.

---

## Technical Report

A full technical report documenting the physics, numerical methods, and validation
of this package is included in the repository:

- **PDF**: [`report/report.pdf`](report/report.pdf)

Supporting files are under `report/`.

---

## License

This project is released under the MIT License. See the LICENSE file for details.

---

## Citing

If you use this software, please cite it using the provided `CITATION.cff` file.
