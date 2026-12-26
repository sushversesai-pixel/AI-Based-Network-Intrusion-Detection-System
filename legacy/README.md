# Legacy Streamlit prototype (preserved)

`legacy/streamlit_app.py` is a copy of the original `nids_main.py` from the
initial repository. It is a small single-file Streamlit demo: it generates
random synthetic data in memory, trains a Random Forest when a button is
clicked, and shows an accuracy value and a confusion matrix.

It is **not** part of the NIDS Sentinel backend/frontend application and is
kept only for reference. It has no persistence, no real traffic processing, no
tests, and no security controls. The random data has no label leakage
protection and the original README accuracy claims were not reproducible.

To run it (optional, separate from NIDS Sentinel):

```powershell
.\.venv\Scripts\python.exe -m pip install streamlit seaborn matplotlib
.\.venv\Scripts\python.exe -m streamlit run legacy\streamlit_app.py
```

Use NIDS Sentinel instead (`start.ps1` / README.md) for the real system.
