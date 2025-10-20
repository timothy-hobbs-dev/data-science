# TMDB Movie Data Analysis

Python-based movie data analysis pipeline using TMDB API and Pandas.

## Features

- API data extraction (Bearer token authentication)
- 11-step data cleaning pipeline
- KPI calculations and rankings
- Franchise vs standalone analysis
- Director and genre metrics
- Professional visualizations

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Add your TMDB Bearer token to .env
# Get from: https://www.themoviedb.org/settings/api
echo "TMDB_API_KEY=your_bearer_token" > .env

# Run analysis
python main_analysis.py
```

## Project Structure

```
├── main_analysis.py          # Main script
├── utils/
│   ├── data_fetcher.py      # API extraction
│   ├── data_cleaner.py      # Data cleaning
│   ├── kpi_calculator.py    # KPI calculations
│   └── visualizer.py        # Visualizations
├── data/
│   ├── movies_raw.csv       # Raw data
│   └── movies_cleaned.csv   # Cleaned data
└── visualizations/           # Generated charts
```

## Outputs

After running:

- `data/movies_cleaned.csv` - Processed dataset
- `analysis_report.txt` - Summary statistics
- `visualizations/*.png` - 5 professional charts

## Analysis Includes

**KPI Rankings:**

- Highest/Lowest Revenue
- Highest/Lowest Budget
- Highest/Lowest Profit
- Highest/Lowest ROI (budget ≥ $10M)
- Most Voted movies
- Highest/Lowest Rated (≥10 votes)
- Most Popular movies

**Advanced Analysis:**

- Custom search queries (genre, cast, director)
- Franchise vs standalone comparison
- Top franchises by revenue
- Top directors by revenue

**Visualizations:**

- Revenue vs Budget trends
- ROI distribution by genre
- Popularity vs Rating
- Yearly box office trends
- Franchise performance comparison

## Technology Stack

- Python 3.10+
- Pandas, NumPy
- Matplotlib, Seaborn
- Requests, python-dotenv

## License

Educational purposes only.
