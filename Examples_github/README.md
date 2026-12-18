# optray — examples

Worked examples showing what optray does, as Jupyter notebooks. Each one is self-contained and already
has its plots and outputs saved, so GitHub renders them inline — you can just read them. The first code
cell prints the optray version it ran against.

## Run them yourself

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                       # installs optray + numpy/scipy/matplotlib
pip install jupyter
jupyter notebook                                        # open a notebook, then Kernel -> Restart & Run All
```

Each notebook just does `import optray as ot`, so it uses whatever optray is installed in the environment
Jupyter is running in.

## The examples

| Notebook | Shows |
|---|---|
| `01_singlet_imaging.ipynb` | One lens end to end: layout, spot, ray fan, wavefront, PSF/Strehl, MTF, through-focus. |
| `02_bending_and_aspheres.ipynb` | A fast singlet with strong spherical aberration: bending (best-form) vs aspherizing to diffraction-limited. |
| `03_tolerancing.ipynb` | Manufacturing tolerancing: a sensitivity table and Monte-Carlo yield, with and without a focus compensator. |
| `04_achromatic_doublet.ipynb` | Designing an N-BK7 / F2 achromatic doublet from first principles; axial colour corrected vs a singlet. |
