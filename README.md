# Sustainability accounting is losing sight of data-centre electricity

Core statistical, econometric, machine-learning and scenario modelling code accompanying the manuscript *"Sustainability accounting is losing sight of data-centre electricity"*.

This repository provides **modelling and estimation templates only** and assumes that all input tables have already been compiled and aligned to their native reporting geographies (local administrative units, place-year panels, campus-year panels, 25-km grid cells and state emission-factor tables). Data-collection and geospatial preprocessing pipelines are intentionally omitted.

## Mapping to manuscript Methods, Equations and Figures

| Script | Methods section | Equations | Main / Extended Data / SI Figures |
| :--- | :--- | :---: | :--- |
| `models/m01_growth_rank_and_targeting.py` | Growth-rank error and targeting performance | Eq. (1) | Fig. 2, Supplementary Table 2 |
| `models/m02_dose_response_and_twfe.py` | Continuous dose–response and widening trend | Eqs. (2), (3) | Fig. 3, Supplementary Table 1 |
| `models/m03_reconciliation_and_counterfactuals.py` | Paired reconciliation, REML mixed-effects pooling and municipal counterfactuals | Eq. (4) | Fig. 4a, Extended Data Fig. 1a–c, Supplementary Fig. 2a |
| `models/m04_satellite_observability_and_thermal.py` | Satellite predictability, matched sample-size check, variance decomposition and thermal balance | — | Fig. 4b–c, Supplementary Fig. 1 |
| `models/m05_siting_validation_and_2035.py` | Spatial/temporal siting validation and 2035 Monte Carlo scenarios | Eq. (5) | Fig. 5, Extended Data Fig. 1d |
| `models/m06_carbon_misallocation_and_equity.py` | Pure data-centre proxy misallocation, US eGRID CO₂ decomposition and Gini equity shift | Eq. (6) | Fig. 6, Supplementary Fig. 2b |

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

## Expected preprocessed input files (`DATA_DIR`)

Place preprocessed CSV files in a directory passed via `--data-dir` (default: `./data/`):

1. **`subnational_levels_changes.csv`** (used by `m01`):
   `country`, `unit_id`, `meter_t0_gwh`, `meter_t1_gwh`, `map_t0_gwh`, `map_t1_gwh`, `prior_meter_change_gwh` (optional)
2. **`dose_response_units.csv`** (used by `m02` Eq. 2):
   `country`, `unit_id`, `dc_share_pct`, `rank_err_light_pct`, `rank_err_pop_pct`
3. **`annual_panel_units.csv`** (used by `m02` Eq. 3):
   `country`, `unit_id`, `year`, `is_top_decile_dc`, `rank_err_light_pct`
4. **`paired_places_panel.csv`** & **`municipal_counterfactual_panel.csv`** (used by `m03` Eq. 4):
   - Paired reconciliation: `place`, `country`, `year`, `dc_change_gwh`, `missed_change_gwh`, `is_control`
   - Counterfactual panel: `country`, `unit_id`, `year`, `annual_electricity_gwh`, `is_host`, `base_year`, `metered_dc_change_gwh`
5. **`localities_features.csv`**, **`campuses_features.csv`**, **`campus_ecostress_annual.csv`** (used by `m04`):
   - Localities: `unit_id`, `country`, `log_electricity`, plus socioeconomic/built/night-light/climate covariates (`feat_*`)
   - Campuses: `campus_id`, `year`, `log_electricity`, plus grouped feature columns (`bldg_*`, `light_*`, `emb_*`, `therm_ml_*`, `therm_eco_*`)
   - Thermal panel: `campus_id`, `year`, `electricity_gwh`, `footprint_km2`, `ecostress_hot_k`
6. **`siting_cells.csv`** & **`announced_projects.csv`** (used by `m05` Eq. 5):
   - Grid cells: `cell_id`, `country`, `lat`, `lon`, `pop_km2`, `pop100_km2`, `light`, `built_frac`, `elev`, `temp`, `has_site_pre2021`, `has_site_post2020`, `base_2024_gwh`, `nat_per_capita_mwh`
   - Announced pipeline: `project_id`, `cell_id`, `country`, `delta_d_gwh`, `realisation_prob`
7. **`unit_dc_counterfactual.csv`**, **`us_state_egrid.csv`**, **`unit_equity_panel.csv`** (used by `m06` Eq. 6):
   - Five-country units: `country`, `unit_id`, `dc_actual_gwh`, `light_share`, `pop_share`
   - US states: `state`, `actual_dc_twh`, `light_share`, `pop_share`, `egrid_ef_g_kwh`
   - Equity panel: `country`, `period`, `unit_id`, `population`, `meter_t0_gwh`, `meter_t1_gwh`, `map_t0_gwh`, `map_t1_gwh`

## Usage

### Run on preprocessed study data

```bash
python run_all.py --data-dir /path/to/preprocessed_data --out-dir outputs
```

Or run any single module directly, for example:

```bash
python -m models.m02_dose_response_and_twfe --data-dir /path/to/preprocessed_data --out-dir outputs
```

### Verify installation with a synthetic smoke test

To confirm that all six modelling modules execute end-to-end without external datasets, run with `--demo` (generates small synthetic tables matching the expected schemas; outputs are for code verification only and do not represent study results):

```bash
python run_all.py --demo --out-dir outputs_demo
```

## Licence

MIT Licence. See `LICENSE` for details.
