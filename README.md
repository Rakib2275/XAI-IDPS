# XAI-IDPS

An explainable intrusion detection and prevention system thesis project.

## Project layout

- `data/`: local datasets, GeoLite2 database, and YARA rules.
- `1_Offline_Benchmark/`: dataset-specific preprocessing and model benchmarks.
- `2_XAI_Evaluation/`: SHAP/LIME evaluation notebooks and scripts.
- `3_Live_XAI_IDPS/`: live detection, profiling, explanations, and response.
- `4_Sandbox_Demo/`: controlled local validation scaffolding.
- `dashboard/`: Streamlit dashboard.
- `saved_models/`, `results/`, `quarantine/`, and `logs/`: generated/runtime data.

## Setup

Use Python 3.10 or newer. From this directory, create and activate a virtual
environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add API keys only if using the corresponding
external reputation services. Never commit `.env`, downloaded datasets, model
artifacts, or the GeoLite2 database.

Live packet capture may require Npcap and elevated permissions on Windows.
ClamAV and its daemon must be installed separately to use ClamAV scanning.

## Implementation status

The project files are scaffolding. Training, evaluation, live monitoring, and
dashboard behavior must be implemented and validated before use. Sandbox
validation should remain local and controlled; the included simulation entry
point does not generate network traffic.
