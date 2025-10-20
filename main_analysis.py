import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv

from utils.data_fetcher import TMDBDataFetcher
from utils.data_cleaner import MovieDataCleaner
from utils.kpi_calculator import KPICalculator
from utils.visualizer import MovieVisualizer


def setup_environment():
    load_dotenv()
    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.width', None)
    pd.set_option('display.float_format', '{:.2f}'.format)
    return os.getenv('TMDB_API_KEY')


def fetch_data(api_key, movie_ids):
    print("\n" + "="*80)
    print("STEP 1: FETCHING MOVIE DATA FROM TMDB API")
    print("="*80)
    
    fetcher = TMDBDataFetcher(api_key)
    raw_data_path = 'data/movies_raw.csv'
    df_raw = fetcher.load_raw_data(raw_data_path)
    
    if df_raw is None:
        print("\nFetching fresh data from TMDB API...\n")
        df_raw = fetcher.fetch_multiple_movies(movie_ids)
        fetcher.save_raw_data(df_raw, raw_data_path)
    else:
        print("✓ Loaded existing raw data from cache")
    
    print(f"\n✓ Raw data shape: {df_raw.shape}")
    return df_raw


def clean_data(df_raw):
    print("\n" + "="*80)
    print("STEP 2: DATA CLEANING AND PREPROCESSING")
    print("="*80)
    
    cleaner = MovieDataCleaner(df_raw)
    df_clean = cleaner.clean_pipeline()
    df_clean.to_csv('data/movies_cleaned.csv', index=False)
    print("\n✓ Cleaned data saved to 'data/movies_cleaned.csv'")
    return df_clean


def perform_kpi_analysis(df_clean):
    print("\n" + "="*80)
    print("STEP 3: KPI IMPLEMENTATION & ANALYSIS")
    print("="*80)
    
    kpi_calc = KPICalculator(df_clean)
    
    print("\n" + "-"*80)
    print("1. MOVIE RANKINGS")
    print("-"*80)
    
    rankings = {
        "Highest Revenue": kpi_calc.get_highest_revenue(10),
        "Highest Budget": kpi_calc.get_highest_budget(10),
        "Highest Profit": kpi_calc.get_highest_profit(10),
        "Lowest Profit": kpi_calc.get_lowest_profit(10),
        "Highest ROI (Budget >= $10M)": kpi_calc.get_highest_roi(10),
        "Lowest ROI (Budget >= $10M)": kpi_calc.get_lowest_roi(10),
        "Most Voted": kpi_calc.get_most_voted(10),
        "Highest Rated (Min 10 votes)": kpi_calc.get_highest_rated(10),
        "Lowest Rated (Min 10 votes)": kpi_calc.get_lowest_rated(10),
        "Most Popular": kpi_calc.get_most_popular(10)
    }
    
    for title, data in rankings.items():
        print(f"\n🏆 {title.upper()}")
        if not data.empty:
            print(data.to_string(index=False))
        else:
            print("  No data available")
    
    print("\n" + "-"*80)
    print("2. ADVANCED SEARCH QUERIES")
    print("-"*80)
    
    print("\n🔍 Search 1: Best-rated Sci-Fi Action movies starring Bruce Willis")
    search_1 = kpi_calc.search_movies(
        genres=['Science Fiction', 'Action'],
        cast=['Bruce Willis'],
        sort_by='vote_average',
        ascending=False
    )
    if not search_1.empty:
        display_cols = ['title', 'release_date', 'genres', 'vote_average', 'vote_count']
        available_cols = [col for col in display_cols if col in search_1.columns]
        print(search_1[available_cols].to_string(index=False))
    else:
        print("  No movies found")
    
    print("\n🔍 Search 2: Movies starring Uma Thurman, directed by Quentin Tarantino")
    search_2 = kpi_calc.search_movies(
        cast=['Uma Thurman'],
        director='Quentin Tarantino',
        sort_by='runtime',
        ascending=True
    )
    if not search_2.empty:
        display_cols = ['title', 'director', 'runtime', 'release_date', 'vote_average']
        available_cols = [col for col in display_cols if col in search_2.columns]
        print(search_2[available_cols].to_string(index=False))
    else:
        print("  No movies found")
    
    print("\n" + "-"*80)
    print("3. FRANCHISE vs STANDALONE ANALYSIS")
    print("-"*80)
    
    comparison = kpi_calc.compare_franchise_vs_standalone()
    if not comparison.empty:
        print("\n📊 Performance Comparison:")
        print(comparison)
    else:
        print("  Unable to generate comparison")
    
    print("\n" + "-"*80)
    print("4. MOST SUCCESSFUL FRANCHISES")
    print("-"*80)
    
    top_franchises = kpi_calc.get_top_franchises(10)
    if not top_franchises.empty:
        print("\n🏆 Top Franchises:")
        print(top_franchises)
    else:
        print("  No franchise data available")
    
    print("\n" + "-"*80)
    print("5. MOST SUCCESSFUL DIRECTORS")
    print("-"*80)
    
    top_directors = kpi_calc.get_top_directors(10)
    if not top_directors.empty:
        print("\n🎥 Top Directors:")
        print(top_directors)
    else:
        print("  No director data available")
    
    return kpi_calc, comparison


def create_visualizations(kpi_calc, comparison):
    print("\n" + "="*80)
    print("STEP 4: DATA VISUALIZATION")
    print("="*80)
    
    visualizer = MovieVisualizer(kpi_calc.df)
    visualizer.create_all_visualizations('visualizations')
    
    if not comparison.empty:
        print("  5. Franchise vs Standalone Comparison...")
        visualizer.plot_franchise_vs_standalone(comparison, 'visualizations/franchise_comparison.png')
        import matplotlib.pyplot as plt
        plt.close()
    
    print("\n✓ All visualizations saved to 'visualizations/' directory")


def generate_summary_report(kpi_calc, comparison):
    print("\n" + "="*80)
    print("📊 SUMMARY REPORT")
    print("="*80)
    
    df = kpi_calc.df
    
    print(f"\n📁 Dataset Overview:")
    print(f"  • Total movies analyzed: {len(df)}")
    print(f"  • Movies with budget data: {df['budget_musd'].notna().sum()}")
    print(f"  • Movies with revenue data: {df['revenue_musd'].notna().sum()}")
    print(f"  • Franchise movies: {df['belongs_to_collection'].notna().sum()}")
    print(f"  • Standalone movies: {df['belongs_to_collection'].isna().sum()}")
    
    print(f"\n💰 Financial Metrics:")
    print(f"  • Average budget: ${df['budget_musd'].mean():.2f}M")
    print(f"  • Average revenue: ${df['revenue_musd'].mean():.2f}M")
    print(f"  • Average profit: ${df['profit_musd'].mean():.2f}M")
    print(f"  • Average ROI: {df['roi'].mean():.2f}x")
    
    print(f"\n⭐ Rating & Popularity:")
    print(f"  • Average rating: {df['vote_average'].mean():.2f}/10")
    print(f"  • Average vote count: {df['vote_count'].mean():.0f}")
    print(f"  • Average popularity: {df['popularity'].mean():.2f}")
    
    print(f"\n🎬 Production:")
    print(f"  • Average runtime: {df['runtime'].mean():.0f} minutes")
    
    if not comparison.empty and 'Franchise' in comparison.index:
        print(f"\n🏆 Franchise vs Standalone:")
        franchise_rev = comparison.loc['Franchise', 'revenue_musd_mean']
        standalone_rev = comparison.loc['Standalone', 'revenue_musd_mean']
        diff = ((franchise_rev - standalone_rev) / standalone_rev) * 100
        print(f"  • Franchise movies earn {diff:+.1f}% more revenue on average")
    
    with open('analysis_report.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("TMDB MOVIE DATA ANALYSIS - SUMMARY REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Dataset Overview:\n")
        f.write(f"  Total movies: {len(df)}\n")
        f.write(f"  Franchise movies: {df['belongs_to_collection'].notna().sum()}\n")
        f.write(f"  Standalone movies: {df['belongs_to_collection'].isna().sum()}\n\n")
        f.write(f"Financial Metrics:\n")
        f.write(f"  Average budget: ${df['budget_musd'].mean():.2f}M\n")
        f.write(f"  Average revenue: ${df['revenue_musd'].mean():.2f}M\n")
        f.write(f"  Average profit: ${df['profit_musd'].mean():.2f}M\n")
        f.write(f"  Average ROI: {df['roi'].mean():.2f}x\n")
    
    print("\n✓ Report saved to 'analysis_report.txt'")
    print("="*80)


def main():
    print("\n" + "="*80)
    print("TMDB MOVIE DATA ANALYSIS PIPELINE")
    print("="*80)
    
    api_key = setup_environment()
    
    if not api_key:
        print("\n❌ ERROR: TMDB_API_KEY not found!")
        print("Please create a .env file with your API key.")
        print("Example: TMDB_API_KEY=your_api_key_here")
        return
    
    movie_ids = [0, 299534, 19995, 140607, 299536, 597, 135397, 420818, 24428, 
                 168259, 99861, 284054, 12445, 181808, 330457, 351286, 109445, 
                 321612, 260513]
    
    try:
        df_raw = fetch_data(api_key, movie_ids)
        df_clean = clean_data(df_raw)
        kpi_calc, comparison = perform_kpi_analysis(df_clean)
        create_visualizations(kpi_calc, comparison)
        generate_summary_report(kpi_calc, comparison)
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE!")
        print("="*80)
        print("\nOutputs generated:")
        print("  📁 data/movies_raw.csv - Raw data")
        print("  📁 data/movies_cleaned.csv - Cleaned data")
        print("  📁 visualizations/ - All visualizations (PNG files)")
        print("  📁 analysis_report.txt - Summary report")
        print("\n" + "="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
