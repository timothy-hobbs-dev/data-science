"""
Data Cleaning and Preprocessing Module
Handles all data cleaning and transformation operations
"""

import pandas as pd
import numpy as np
import json
from typing import Any


class MovieDataCleaner:
    """Cleans and preprocesses movie data"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the data cleaner
        
        Args:
            df: Raw movie DataFrame
        """
        self.df = df.copy()
    
    def clean_pipeline(self) -> pd.DataFrame:
        """
        Execute the complete cleaning pipeline
        
        Returns:
            Cleaned DataFrame
        """
        print("Starting data cleaning pipeline...")
        
        # Step 1: Drop irrelevant columns
        self._drop_irrelevant_columns()
        
        # Step 2-3: Process JSON-like columns
        self._process_json_columns()
        
        # Step 5: Convert column datatypes
        self._convert_datatypes()
        
        # Step 6: Replace unrealistic values
        self._handle_unrealistic_values()
        
        # Step 7: Remove duplicates and handle missing IDs/titles
        self._remove_duplicates()
        
        # Step 8: Keep rows with at least 10 non-NaN values
        self._filter_by_completeness()
        
        # Step 9: Filter for released movies only
        self._filter_released_movies()
        
        # Step 10-11: Reorder columns and reset index
        self._reorder_and_finalize()
        
        print("Data cleaning completed!")
        return self.df
    
    def _drop_irrelevant_columns(self):
        """Step 1: Drop irrelevant columns"""
        print("Step 1: Dropping irrelevant columns...")
        columns_to_drop = ['adult', 'imdb_id', 'original_title', 'video', 'homepage']
        existing_cols = [col for col in columns_to_drop if col in self.df.columns]
        self.df.drop(columns=existing_cols, inplace=True, errors='ignore')
    
    def _process_json_columns(self):
        """Steps 2-4: Process JSON-like columns"""
        print("Steps 2-4: Processing JSON columns...")
        
        # Process belongs_to_collection
        if 'belongs_to_collection' in self.df.columns:
            self.df['belongs_to_collection'] = self.df['belongs_to_collection'].apply(
                lambda x: self._extract_json_field(x, 'name')
            )
        
        # Process genres
        if 'genres' in self.df.columns:
            self.df['genres'] = self.df['genres'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        # Process spoken_languages
        if 'spoken_languages' in self.df.columns:
            self.df['spoken_languages'] = self.df['spoken_languages'].apply(
                lambda x: self._extract_json_list(x, 'english_name', separator='|')
            )
        
        # Process production_countries
        if 'production_countries' in self.df.columns:
            self.df['production_countries'] = self.df['production_countries'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        # Process production_companies
        if 'production_companies' in self.df.columns:
            self.df['production_companies'] = self.df['production_companies'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        # Process cast (already a list)
        if 'cast' in self.df.columns:
            self.df['cast'] = self.df['cast'].apply(
                lambda x: self._list_to_string(x, separator='|')
            )
    
    @staticmethod
    def _extract_json_field(data: Any, field: str) -> Any:
        """Extract a specific field from JSON-like data"""
        if pd.isna(data) or data is None:
            return np.nan
        
        try:
            if isinstance(data, str):
                data = json.loads(data.replace("'", '"'))
            
            if isinstance(data, dict):
                return data.get(field, np.nan)
            return np.nan
        except:
            return np.nan
    
    @staticmethod
    def _extract_json_list(data: Any, field: str, separator: str = '|') -> str:
        """Extract list of values from JSON-like data"""
        # Handle None first
        if data is None:
            return np.nan
        
        # Check for NaN (works for scalars)
        try:
            if pd.isna(data):
                return np.nan
        except (TypeError, ValueError):
            pass  # data is not a scalar, continue
        
        try:
            # If already a list, process it directly
            if isinstance(data, list):
                values = [item.get(field, '') for item in data if isinstance(item, dict)]
                values = [v for v in values if v]  # Remove empty strings
                return separator.join(values) if values else np.nan
            
            # If string, try to parse as JSON
            if isinstance(data, str):
                data = json.loads(data.replace("'", '"'))
                if isinstance(data, list):
                    values = [item.get(field, '') for item in data if isinstance(item, dict)]
                    values = [v for v in values if v]
                    return separator.join(values) if values else np.nan
            
            return np.nan
        except:
            return np.nan
    
    @staticmethod
    def _list_to_string(data: Any, separator: str = '|') -> str:
        """Convert list to string"""
        # Handle None and empty string first
        if data is None or data == '':
            return np.nan
        
        # Check for NaN (works for scalars)
        try:
            if pd.isna(data):
                return np.nan
        except (TypeError, ValueError):
            pass  # data is not a scalar, continue
        
        try:
            # If already a list, process it directly
            if isinstance(data, list):
                values = [str(item) for item in data if item]
                return separator.join(values) if values else np.nan
            
            # If string, try to parse as list
            if isinstance(data, str):
                data = json.loads(data.replace("'", '"'))
                if isinstance(data, list):
                    values = [str(item) for item in data if item]
                    return separator.join(values) if values else np.nan
            
            return np.nan
        except:
            return np.nan
    
    def _convert_datatypes(self):
        """Step 5: Convert column datatypes"""
        print("Step 5: Converting datatypes...")
        
        # Convert numeric columns
        numeric_cols = ['budget', 'id', 'popularity', 'revenue', 'runtime', 
                       'vote_count', 'vote_average']
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        
        # Convert release_date to datetime
        if 'release_date' in self.df.columns:
            self.df['release_date'] = pd.to_datetime(self.df['release_date'], errors='coerce')
    
    def _handle_unrealistic_values(self):
        """Step 6: Replace unrealistic values"""
        print("Step 6: Handling unrealistic values...")
        
        # Replace 0 values with NaN for budget, revenue, runtime
        for col in ['budget', 'revenue', 'runtime']:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(0, np.nan)
        
        # Convert budget and revenue to million USD
        if 'budget' in self.df.columns:
            self.df['budget_musd'] = self.df['budget'] / 1_000_000
            self.df.drop(columns=['budget'], inplace=True)
        
        if 'revenue' in self.df.columns:
            self.df['revenue_musd'] = self.df['revenue'] / 1_000_000
            self.df.drop(columns=['revenue'], inplace=True)
        
        # Handle vote_count = 0
        if 'vote_count' in self.df.columns and 'vote_average' in self.df.columns:
            # Set vote_average to NaN where vote_count is 0
            self.df.loc[self.df['vote_count'] == 0, 'vote_average'] = np.nan
        
        # Replace known placeholders in text fields
        text_cols = ['overview', 'tagline']
        for col in text_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(['No Data', 'no data', '', 'N/A'], np.nan)
    
    def _remove_duplicates(self):
        """Step 7: Remove duplicates and handle missing IDs/titles"""
        print("Step 7: Removing duplicates...")
        
        # Remove rows with missing id or title
        if 'id' in self.df.columns:
            self.df = self.df[self.df['id'].notna()]
        
        if 'title' in self.df.columns:
            self.df = self.df[self.df['title'].notna()]
        
        # Remove duplicates based on id
        if 'id' in self.df.columns:
            self.df = self.df.drop_duplicates(subset=['id'], keep='first')
    
    def _filter_by_completeness(self):
        """Step 8: Keep rows with at least 10 non-NaN values"""
        print("Step 8: Filtering by data completeness...")
        initial_count = len(self.df)
        self.df = self.df[self.df.notna().sum(axis=1) >= 10]
        removed = initial_count - len(self.df)
        print(f"  Removed {removed} rows with insufficient data")
    
    def _filter_released_movies(self):
        """Step 9: Filter for released movies only"""
        print("Step 9: Filtering for released movies...")
        if 'status' in self.df.columns:
            initial_count = len(self.df)
            self.df = self.df[self.df['status'] == 'Released']
            self.df.drop(columns=['status'], inplace=True)
            removed = initial_count - len(self.df)
            print(f"  Removed {removed} non-released movies")
    
    def _reorder_and_finalize(self):
        """Steps 10-11: Reorder columns and reset index"""
        print("Steps 10-11: Reordering columns and resetting index...")
        
        desired_order = [
            'id', 'title', 'tagline', 'release_date', 'genres', 'belongs_to_collection',
            'original_language', 'budget_musd', 'revenue_musd', 'production_companies',
            'production_countries', 'vote_count', 'vote_average', 'popularity', 'runtime',
            'overview', 'spoken_languages', 'poster_path', 'cast', 'cast_size', 
            'director', 'crew_size'
        ]
        
        # Only include columns that exist
        existing_order = [col for col in desired_order if col in self.df.columns]
        
        # Add any remaining columns not in desired_order
        remaining_cols = [col for col in self.df.columns if col not in existing_order]
        final_order = existing_order + remaining_cols
        
        self.df = self.df[final_order]
        self.df.reset_index(drop=True, inplace=True)

