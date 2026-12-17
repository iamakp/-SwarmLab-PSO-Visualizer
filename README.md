# SwarmLab — Purple Dashboard Edition

This version redesigns the PSO assignment dashboard using the supplied dark-purple analytics dashboard as visual inspiration.

## Run on Windows
1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Open PowerShell in that folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Or double-click `run_windows.bat`.

Open `http://localhost:8501`.

## Features
- Purple gradient dashboard and dark analytics panels
- Four metric cards
- Interactive PSO controls
- Sphere, Rastrigin and Himmelblau functions
- Large search visualization with particles and global-best marker
- Playable animation and iteration inspection
- Convergence analytics and PSO theory

Requires Python 3.9+ and internet for first package installation.
