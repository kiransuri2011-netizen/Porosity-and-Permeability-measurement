# Porosity and Permeability Measurement in Porous Rocks Using Python

An interactive, university-level **Applied Petroleum Engineering** virtual laboratory built with **Python, Streamlit, NumPy, Pandas, Matplotlib, Plotly, and SciPy**.

## Project Structure

- `app.py` — Interactive Streamlit application with 4 tabs (Porosity Lab, Permeability Lab, Reservoir Synthesis, Lab Report & Viva Guide).
- `petrophysics.py` — Petroleum engineering calculation engine (core volumetrics, Darcy's law, compressible gas flow, Klinkenberg correction, Kozeny–Carman, RQI/FZI).
- `visualizations.py` — Dynamic 2D rock thin-section generator (SciPy + Matplotlib), 3D cylindrical core plug (Plotly), Hassler core-flood schematic & axial pressure profile, and Poroperm cross-plots.
- `test_petrophysics.py` — Automated verification suite for equations, visualizations, and Streamlit app rendering.
- `.streamlit/config.toml` — Engineering dark theme configuration.

## How to Run

```bash
cd /Users/jaisuri/Documents/porosity_permeability_lab
.venv/bin/streamlit run app.py
```

Or run the test suite:

```bash
.venv/bin/python -m unittest test_petrophysics.py -v
```
