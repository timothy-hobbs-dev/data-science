"""
KPI Calculator Module
Implements key performance indicators and ranking functions
"""

import pandas as pd
import numpy as np
from typing import Optional, List


class KPICalculator:
    """Calculate KPIs and perform rankings on movie data"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the KPI calculator
        
        Args:
            df: Cleaned movie DataFrame
        """
        self.df = df.copy()
        self._add_calculated_fields()
    
    def _add_calculated_fields(self):
        """Add profit and ROI columns"""
        if 'revenue_musd' in self.df.columns and 'budget_musd' in self.df.columns:
            self.df['profit_musd'] = self.df['revenue_musd'] - self.df['budget_musd']
            
            # Calculate ROI (avoid division by zero)
            self.df['roi'] = np.where(
                self.df['budget_musd'] > 0,
                self.df['revenue_musd'] / self.df['budget_musd'],
                np.nan
            )
    
    def rank_movies(self, 
                    metric: str, 
                    ascending: bool = False, 
                    top_n: int = 10,
                    filters: Optional[dict] = None) -> pd.DataFrame:
        """
        User-defined function to rank movies by a specific metric
        
        Args:
            metric: Column name to rank by
            ascending: Sort order (False = highest first)
            top_n: Number of top movies to return
            filters: Dictionary of filters to apply (e.g., {'budget_musd': '>=10'})
            
        Returns:
            DataFrame with top N ranked movies
        """
        df_filtered = self.df.copy()
        
        # Apply filters
        if filters:
            for col, condition in filters.items():
                if col in df_filtered.columns:
                    if condition.startswith('>='):
                        threshold = float(condition[2:])
                        df_filtered = df_filtered[df_filtered[col] >= threshold]
                    elif condition.startswith('<='):
                        threshold = float(condition[2:])
                        df_filtered = df_filtered[df_filtered[col] <= threshold]
                    elif condition.startswith('>'):
                        threshold = float(condition[1:])
                        df_filtered = df_filtered[df_filtered[col] > threshold]
                    elif condition.startswith('<'):
                        threshold = float(condition[1:])
                        df_filtered = df_filtered[df_filtered[col] < threshold]
        
        # Remove rows with NaN in the metric column
        df_filtered = df_filtered[df_filtered[metric].notna()]
        
        # Sort and return top N
        result = df_filtered.sort_values(by=metric, ascending=ascending).head(top_n)
        
        return result[['title', 'release_date', metric]]
    
    def get_highest_revenue(self, top_n: int = 10) -> pd.DataFrame:
        """Get movies with highest revenue"""
        return self.rank_movies('revenue_musd', ascending=False, top_n=top_n)
    
    def get_highest_budget(self, top_n: int = 10) -> pd.DataFrame:
        """Get movies with highest budget"""
        return self.rank_movies('budget_musd', ascending=False, top_n=top_n)
    
    def get_highest_profit(self, top_n: int = 10) -> pd.DataFrame:
        """Get movies with highest profit"""
        return self.rank_movies('profit_musd', ascending=False, top_n=top_n)
    
    def get_lowest_profit(self, top_n: int = 10) -> pd.DataFrame:
        """Get movies with lowest profit"""
        return self.rank_movies('profit_musd', ascending=True, top_n=top_n)
    
    def get_highest_roi(self, top_n: int = 10, min_budget: float = 10.0) -> pd.DataFrame:
        """Get movies with highest ROI (min budget >= 10M)"""
        return self.rank_movies('roi', ascending=False, top_n=top_n, 
                               filters={'budget_musd': f'>={min_budget}'})
    
    def get_lowest_roi(self, top_n: int = 10, min_budget: float = 10.0) -> pd.DataFrame:
        """Get movies with lowest ROI (min budget >= 10M)"""
        return self.rank_movies('roi', ascending=True, top_n=top_n, 
                               filters={'budget_musd': f'>={min_budget}'})
    
    def get_most_voted(self, top_n: int = 10) -> pd.DataFrame:
        """Get most voted movies"""
        return self.rank_movies('vote_count', ascending=False, top_n=top_n)
    
    def get_highest_rated(self, top_n: int = 10, min_votes: int = 10) -> pd.DataFrame:
        """Get highest rated movies (min votes >= 10)"""
        return self.rank_movies('vote_average', ascending=False, top_n=top_n,
                               filters={'vote_count': f'>={min_votes}'})
    
    def get_lowest_rated(self, top_n: int = 10, min_votes: int = 10) -> pd.DataFrame:
        """Get lowest rated movies (min votes >= 10)"""
        return self.rank_movies('vote_average', ascending=True, top_n=top_n,
                               filters={'vote_count': f'>={min_votes}'})
    
    def get_most_popular(self, top_n: int = 10) -> pd.DataFrame:
        """Get most popular movies"""
        return self.rank_movies('popularity', ascending=False, top_n=top_n)
    
    def search_movies(self, 
                     genres: Optional[List[str]] = None,
                     cast: Optional[List[str]] = None,
                     director: Optional[str] = None,
                     sort_by: str = 'vote_average',
                     ascending: bool = False) -> pd.DataFrame:
        """
        Advanced movie search with multiple filters
        
        Args:
            genres: List of genres to filter by (uses AND logic)
            cast: List of cast members to filter by (uses AND logic)
            director: Director name to filter by
            sort_by: Column to sort results by
            ascending: Sort order
            
        Returns:
            Filtered and sorted DataFrame
        """
        df_filtered = self.df.copy()
        
        # Filter by genres
        if genres and 'genres' in df_filtered.columns:
            for genre in genres:
                df_filtered = df_filtered[
                    df_filtered['genres'].fillna('').str.contains(genre, case=False, na=False)
                ]
        
        # Filter by cast
        if cast and 'cast' in df_filtered.columns:
            for actor in cast:
                df_filtered = df_filtered[
                    df_filtered['cast'].fillna('').str.contains(actor, case=False, na=False)
                ]
        
        # Filter by director
        if director and 'director' in df_filtered.columns:
            df_filtered = df_filtered[
                df_filtered['director'].fillna('').str.contains(director, case=False, na=False)
            ]
        
        # Remove rows with NaN in sort column
        if sort_by in df_filtered.columns:
            df_filtered = df_filtered[df_filtered[sort_by].notna()]
        
        # Sort results
        if sort_by in df_filtered.columns:
            df_filtered = df_filtered.sort_values(by=sort_by, ascending=ascending)
        
        return df_filtered
    
    def compare_franchise_vs_standalone(self) -> pd.DataFrame:
        """
        Compare franchise vs standalone movies
        
        Returns:
            DataFrame with comparison metrics
        """
        if 'belongs_to_collection' not in self.df.columns:
            return pd.DataFrame()
        
        # Create franchise indicator
        df_temp = self.df.copy()
        df_temp['is_franchise'] = df_temp['belongs_to_collection'].notna()
        
        # Group by franchise status
        comparison = df_temp.groupby('is_franchise').agg({
            'revenue_musd': ['mean', 'median'],
            'roi': ['mean', 'median'],
            'budget_musd': 'mean',
            'popularity': 'mean',
            'vote_average': 'mean',
            'id': 'count'  # Count of movies
        }).round(2)
        
        # Flatten column names
        comparison.columns = ['_'.join(col).strip() for col in comparison.columns.values]
        comparison = comparison.rename(columns={'id_count': 'movie_count'})
        
        # Rename index
        comparison.index = ['Standalone', 'Franchise']
        
        return comparison
    
    def get_top_franchises(self, top_n: int = 10) -> pd.DataFrame:
        """
        Find most successful movie franchises
        
        Returns:
            DataFrame with franchise statistics
        """
        if 'belongs_to_collection' not in self.df.columns:
            return pd.DataFrame()
        
        # Filter for franchise movies only
        franchise_movies = self.df[self.df['belongs_to_collection'].notna()].copy()
        
        if franchise_movies.empty:
            return pd.DataFrame()
        
        # Group by franchise
        franchise_stats = franchise_movies.groupby('belongs_to_collection').agg({
            'id': 'count',
            'budget_musd': ['sum', 'mean'],
            'revenue_musd': ['sum', 'mean'],
            'vote_average': 'mean'
        }).round(2)
        
        # Flatten column names
        franchise_stats.columns = ['_'.join(col).strip() for col in franchise_stats.columns.values]
        franchise_stats = franchise_stats.rename(columns={
            'id_count': 'total_movies',
            'budget_musd_sum': 'total_budget',
            'budget_musd_mean': 'mean_budget',
            'revenue_musd_sum': 'total_revenue',
            'revenue_musd_mean': 'mean_revenue',
            'vote_average_mean': 'mean_rating'
        })
        
        # Sort by total revenue
        franchise_stats = franchise_stats.sort_values('total_revenue', ascending=False).head(top_n)
        
        return franchise_stats
    
    def get_top_directors(self, top_n: int = 10) -> pd.DataFrame:
        """
        Find most successful directors
        
        Returns:
            DataFrame with director statistics
        """
        if 'director' not in self.df.columns:
            return pd.DataFrame()
        
        # Filter for movies with director info
        director_movies = self.df[self.df['director'].notna()].copy()
        
        if director_movies.empty:
            return pd.DataFrame()
        
        # Group by director
        director_stats = director_movies.groupby('director').agg({
            'id': 'count',
            'revenue_musd': ['sum', 'mean'],
            'vote_average': 'mean'
        }).round(2)
        
        # Flatten column names
        director_stats.columns = ['_'.join(col).strip() for col in director_stats.columns.values]
        director_stats = director_stats.rename(columns={
            'id_count': 'total_movies',
            'revenue_musd_sum': 'total_revenue',
            'revenue_musd_mean': 'mean_revenue',
            'vote_average_mean': 'mean_rating'
        })
        
        # Sort by total revenue
        director_stats = director_stats.sort_values('total_revenue', ascending=False).head(top_n)
        
        return director_stats


