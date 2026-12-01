# COMM 5500 Introduction to Computational Social Science Research: final paper analysis

Standalone analysis code for the COMM 5500 final paper. It reuses the **filtered Reddit data** from the
[`reddit-ai-politicization`](https://github.com/ramirza1/reddit-ai-politicization) project (read-only),
but every script here is written for this paper from the ground up; no code is copied from that repo.

**No Reddit data is stored in Git.** Data lives on the external drive and in local working folders,
set in `config/paths.yaml`.

## Layout

```
config/
  paths.example.yaml   copy to paths.yaml (not in Git) and edit for this computer
docs/                  notes on data and methods
scripts/               analysis scripts, numbered in run order
tests/                 checks on small fake data
outputs/               figures and tables (not in Git)
```

## Setup (Windows, PowerShell)

```
cd "C:\Users\rmirza\Documents\OneDrive\Documents\Work, Research, Articles and Blog Posts\PhD\Year 2\COMM 5500 Introduction to Computational Social Science Research"
git clone https://github.com/ramirza1/COMM_5500_Project-Analysis.git "COMM_5500_Project Analysis"
cd "COMM_5500_Project Analysis"
python -m venv C:\Users\rmirza\venvs\comm5500        # venv lives outside OneDrive
C:\Users\rmirza\venvs\comm5500\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy config\paths.example.yaml config\paths.yaml     # then edit paths.yaml
```

The repo is inside OneDrive, so the virtual environment is kept outside it
(`C:\Users\rmirza\venvs\comm5500`) to stop OneDrive syncing thousands of package files.
Activate it each session with `C:\Users\rmirza\venvs\comm5500\Scripts\Activate.ps1`.

Topic modelling needs extra, large packages (PyTorch): install them only if that stage is used,
with `pip install torch` (CPU build) and then `pip install -r requirements-topics.txt`.

VS Code: open the repo folder, then Ctrl+Shift+P > **Python: Select Interpreter** > **Enter interpreter path**,
then `C:\Users\rmirza\venvs\comm5500\Scripts\python.exe`. VS Code remembers it for this folder and
activates the venv in new terminals and notebooks.

R scripts: open `COMM_5500_Project-Analysis.Rproj` in RStudio (or the repo folder in VS Code).

## Status

- 1 Dec 2026: repo created with infrastructure only; analysis scripts to be written.
