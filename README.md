# Metro Interstate Traffic Volume Analysis

This project analyzes the Metro Interstate Traffic Volume dataset, inspired by a typical Kaggle data science workflow. The goal is to explore, visualize, and model traffic volume data in relation to weather and time features.

## Dataset

- **File:** `Metro_Interstate_Traffic_Volume.csv`
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Metro+Interstate+Traffic+Volume)
- **Description:** Contains hourly weather and traffic data for the I-94 Interstate highway in Minneapolis-St Paul, MN.

## Project Structure

- `main.py` — Main analysis script (data loading, EDA, visualization, modeling)
- `Metro_Interstate_Traffic_Volume.csv` — Dataset
- `requirements.txt` — Python dependencies
- `correlation_heatmap.png` — Correlation heatmap visualization
- `hourly_avg.png` — Hourly average traffic volume plot
- `weather_traffic.png` — Weather vs. traffic volume plot

## Exploratory Data Analysis (EDA)

- Data cleaning and preprocessing
- Feature engineering (e.g., extracting hour, day, month)
- Visualizations:
  - Traffic volume by hour, day, and weather
  - Correlation heatmap
  - Weather impact on traffic

## Modeling (if applicable)

- Regression models to predict traffic volume
- Model evaluation (RMSE, MAE, etc.)

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the analysis:**
   ```bash
   python main.py
   ```

## Results

- Key visualizations are saved as PNG files in the project root.
- Insights and findings are printed to the console and/or saved as images.

## Requirements

- Python 3.7+
- See `requirements.txt` for package list

## Acknowledgements

- Dataset: UCI Machine Learning Repository
- Inspired by Kaggle-style data science projects

## License

This project is licensed under the MIT License.
