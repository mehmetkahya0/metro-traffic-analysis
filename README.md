## Metro Interstate Traffic Volume: From EDA to Transit Service Planning

![Service headway (weekday)](graphs/service_headway_weekday.png)

Cover: Example weekday headway profile using q90 demand

### Abstract
This project explores how hourly traffic volume relates to weather conditions and time-of-day patterns using the Metro Interstate Traffic Volume dataset. Beyond descriptive analytics, it operationalizes insights into a simple transit service planning module, proposing headways, departures per hour, and vehicle requirements under varying weather and day-type scenarios. The end result is both an analytical report and actionable planning artifacts (CSV plans and visual headway profiles).

### Motivation and Objective
- Primary question: Does rain materially affect traffic volume on the I-94 corridor, and how do time-of-day and day-type (weekday/weekend) modulate demand?
- Practical goal: Translate observed demand distributions into a usable plan for public transit frequency and fleet allocation, accounting for peak periods and adverse weather.

### Dataset
- File: `Metro_Interstate_Traffic_Volume.csv`
- Source: UCI Machine Learning Repository (`https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume`)
- Description: Hourly weather and traffic data (Minneapolis–St Paul, MN). Key columns include `traffic_volume`, `date_time`, `weather_main`, `rain_1h`, `snow_1h`, `clouds_all`, and `temp`.

### Methods
1. Data preparation
   - Parse `date_time`; derive `hour`, `day_of_week`, `month`.
   - Create `rain_flag` (1 if `rain_1h` > 0 else 0) and `rain_intensity` categories.
2. Descriptive analytics and visualization
   - Hourly averages, weather-conditioned boxplots, correlation heatmap.
3. Statistical relationship between rain and traffic
   - Pearson and Spearman correlations (`rain_1h` vs `traffic_volume`).
   - Group comparisons: Welch’s t-test and Mann–Whitney U for Rain vs No Rain.
   - Effect size: mean difference and approximate Cohen’s d.
4. Additional analyses
   - Peak vs Off-peak comparisons (07–09 and 16–18 as peaks).
   - Lagged rain effect (1-hour lag) using hexbin visualization and correlations.
   - Weekday vs Weekend interaction with rain.
   - Rain intensity bands with 95% CI on mean traffic.
5. Transit service planning (MVP)
   - Compute hour-level demand quantiles (q50, q90) by `day_type` (weekday/weekend), `rain_flag`, and `hour`.
   - Given vehicle capacity, target load factor, and cycle time, derive hourly headways, departures per hour, and vehicles required.

### Key Findings (Sample Run)
- Correlation with rain is negligible: Pearson r ≈ 0.005 (p ≈ 0.30); Spearman ρ ≈ 0.005 (p ≈ 0.30).
- Mean traffic difference (Rain − No rain) ≈ +35 vehicles/hour, not statistically or practically meaningful (Cohen’s d ≈ 0.02).
- Interactions matter more than raw rain:
  - Peak hours show small, non-significant deviations by rain.
  - Weekend vs weekday differences are stronger; weekends often show lower volume.
  - Lagged rain (t−1) has no meaningful association with traffic.

These results indicate that while rain alone is weakly informative, time-of-day and day-type should drive service planning, with weather acting as a risk modifier.

### Transit Service Planning Module
The module turns empirical demand into an hourly service plan under selected conditions (weekday/weekend × rain/no-rain) and a chosen coverage quantile (default q90).

Assumptions (configurable in `main.py`):
- `vehicle_capacity` (default 120 passengers)
- `target_load_factor` (default 0.85)
- `cycle_minutes` (default 60 minutes round-trip)
- `quantile_to_use` (default `q90`, can use `q50` for median)

Computation per hour h:
- Effective capacity per departure: C_eff = vehicle_capacity × target_load_factor
- Departures per hour: D_h = ceil(max(qX_demand_h / C_eff, 1))
- Headway (minutes): H_h = 60 / D_h
- Vehicles required: V_h = ceil(cycle_minutes / H_h)

Outputs (saved to `graphs/`):
- CSV plans:
  - `service_plan_weekday_norain.csv`
  - `service_plan_weekday_rain.csv`
  - `service_plan_weekend_norain.csv`
  - `service_plan_weekend_rain.csv`
- Visual headway profiles:
  - `service_headway_weekday.png`
  - `service_headway_weekend.png`

These artifacts support scheduling decisions by hour, adjusted for day-type and weather, with a tunable risk posture via the selected demand quantile.

### Parametric Scenario Examples
You can tune planning parameters in `main.py` to reflect different modes and operating conditions. After edits, rerun `python main.py` to regenerate plans and figures.

Example A — Standard bus line
- vehicle_capacity: 90
- target_load_factor: 0.85
- cycle_minutes: 50
- quantile_to_use: q90 (robust to peaks)

Example B — Metro service
- vehicle_capacity: 1000
- target_load_factor: 0.85
- cycle_minutes: 120
- quantile_to_use: q50 (median-based)

Where to change in `main.py`:
```python
vehicle_capacity = 120
target_load_factor = 0.85
cycle_minutes = 60
quantile_to_use = 'q90'
```
Outputs will be written to `graphs/` as CSVs and PNGs, reflecting the new parameters.

### Generated Analytics and Figures
All figures are written to the `graphs/` directory:
- Demand patterns:
  - `hourly_avg.png` — Hourly average traffic volume
  - `weather_traffic.png` — Traffic by weather condition
  - `correlation_heatmap.png` — Numeric feature correlations
- Rain impact suite:
  - `traffic_by_rain_flag.png` — Rain vs No Rain (boxplot)
  - `traffic_by_rain_intensity.png` — By rain intensity (boxplot)
  - `traffic_by_rain_intensity_bar.png` — Mean ± 95% CI by intensity
  - `traffic_by_rain_peak.png`, `traffic_by_rain_offpeak.png` — Peak vs Off-peak
  - `traffic_by_rain_weekend.png` — Weekday vs Weekend × Rain
  - `traffic_vs_lagged_rain_hexbin.png` — Traffic vs lagged rain
- Text summary:
  - `rain_traffic_summary.txt` — All statistical results appended

### How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the analysis and planning:
   ```bash
   python main.py
   ```
3. Inspect outputs in `graphs/` (PNGs and CSVs) and the textual report `graphs/rain_traffic_summary.txt`.

### Reproducibility Notes
- Python ≥ 3.8 recommended. See `requirements.txt` for exact package versions (pandas, seaborn, matplotlib, scipy, numpy).
- The script sets a non-interactive Matplotlib backend to ensure headless rendering.

### Limitations
- Single-corridor, hourly aggregation; no explicit incidents, travel time, or route-level transit data.
- Weather features limited to basic hourly aggregates; micro-climate and precipitation duration not modeled.
- Planning logic is a simplified heuristic; real operations also consider layover, crew rules, fleet mix, and interlining.

### Future Work
- Multivariate models (e.g., gradient boosted trees) with feature importance and partial dependence for richer policy insights.
- Seasonal segmentation and holiday effects; special events detection.
- ARIMAX/Prophet with exogenous weather for short-term forecasting.
- Optimization layer to minimize cost under service constraints and reliability targets.
- Configuration via YAML/JSON and a small CLI to generate scenario-specific plans.

### Repository Structure
- `main.py` — End-to-end analysis and planning pipeline
- `Metro_Interstate_Traffic_Volume.csv` — Dataset
- `graphs/` — All generated figures, CSV plans, and `rain_traffic_summary.txt`
- `requirements.txt` — Python dependencies
- `README.md` — This document

### License
MIT License. See `LICENSE` if provided; otherwise default terms apply to code in this repository.

### Author
Made by Mehmet Kahya — 2025
- GitHub: https://github.com/mehmetkahya0
- LinkedIn: https://www.linkedin.com/in/mehmet-kahya/
- Email: mehmetkahyakas5@gmail.com