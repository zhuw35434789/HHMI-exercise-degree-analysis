# HHMI case study — IPEDS completions analysis

Python reads the NCES IPEDS Trend Generator Excel export and writes summary stats plus optional CSV/report under `analysis/outputs/` (ignored by git; regenerate after clone).

## Run

```bash
pip install -r analysis/requirements.txt
python analysis/cc_completions_analysis.py
```

Place your Trend Generator `.xlsx` in this folder, or pass `--excel path/to/file.xlsx`.
