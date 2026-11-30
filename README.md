# Sustainability accounting is losing sight of data-centre electricity

Core statistical, econometric, machine-learning and scenario modelling code for *"Sustainability accounting is losing sight of data-centre electricity"*. All modules assume preprocessed, analysis-ready input tables.

## Structure

- `run_all.py`: runs all six modelling modules in sequence (supports `--demo` for a quick synthetic check).
- `models/m01_growth_rank_and_targeting.py`: static vs growth correlations, growth-rank error (Eq. 1) and top-10% targeting capture.
- `models/m02_dose_response_and_twfe.py`: restricted cubic spline dose–response (Eq. 2) and two-way fixed-effects panel (Eq. 3).
- `models/m03_reconciliation_and_counterfactuals.py`: paired reconciliation, REML random-slope model (Eq. 4) and anchored municipal counterfactuals.
- `models/m04_satellite_observability_and_thermal.py`: locality MLP vs campus-grouped Ridge ablations, matched-N control, variance decomposition and thermal energy balance.
- `models/m05_siting_validation_and_2035.py`: temporal and spatial-block siting validation and 2035 Monte Carlo cluster scenarios (Eq. 5).
- `models/m06_carbon_misallocation_and_equity.py`: proxy misallocation, US eGRID CO2 decomposition (Eq. 6) and Gini inequality comparison.

## Usage

```bash
pip install -r requirements.txt
python run_all.py --data-dir /path/to/data --out-dir outputs
```

To verify the installation without external data:

```bash
python run_all.py --demo --out-dir outputs_demo
```

## Licence

MIT License.
