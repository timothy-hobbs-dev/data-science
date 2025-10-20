import pandas as pd
import numpy as np
import json
from typing import Any


class MovieDataCleaner:
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
    
    def clean_pipeline(self) -> pd.DataFrame:
        print("Starting data cleaning pipeline...")
        self._drop_irrelevant_columns()
        self._process_json_columns()
        self._convert_datatypes()
        self._handle_unrealistic_values()
        self._remove_duplicates()
        self._filter_by_completeness()
        self._filter_released_movies()
        self._reorder_and_finalize()
        print("Data cleaning completed!")
        return self.df
    
    def _drop_irrelevant_columns(self):
        print("Step 1: Dropping irrelevant columns...")
        columns_to_drop = ['adult', 'imdb_id', 'original_title', 'video', 'homepage']
        existing_cols = [col for col in columns_to_drop if col in self.df.columns]
        self.df.drop(columns=existing_cols, inplace=True, errors='ignore')
    
    def _process_json_columns(self):
        print("Steps 2-4: Processing JSON columns...")
        
        if 'belongs_to_collection' in self.df.columns:
            self.df['belongs_to_collection'] = self.df['belongs_to_collection'].apply(
                lambda x: self._extract_json_field(x, 'name')
            )
        
        if 'genres' in self.df.columns:
            self.df['genres'] = self.df['genres'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        if 'spoken_languages' in self.df.columns:
            self.df['spoken_languages'] = self.df['spoken_languages'].apply(
                lambda x: self._extract_json_list(x, 'english_name', separator='|')
            )
        
        if 'production_countries' in self.df.columns:
            self.df['production_countries'] = self.df['production_countries'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        if 'production_companies' in self.df.columns:
            self.df['production_companies'] = self.df['production_companies'].apply(
                lambda x: self._extract_json_list(x, 'name', separator='|')
            )
        
        if 'cast' in self.df.columns:
            self.df['cast'] = self.df['cast'].apply(
                lambda x: self._list_to_string(x, separator='|')
            )
    
    @staticmethod
    def _extract_json_field(data: Any, field: str) -> Any:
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
        if data is None:
            return np.nan
        try:
            if pd.isna(data):
                return np.nan
        except (TypeError, ValueError):
            pass
        try:
            if isinstance(data, list):
                values = [item.get(field, '') for item in data if isinstance(item, dict)]
                values = [v for v in values if v]
                return separator.join(values) if values else np.nan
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
        if data is None or data == '':
            return np.nan
        try:
            if pd.isna(data):
                return np.nan
        except (TypeError, ValueError):
            pass
        try:
            if isinstance(data, list):
                values = [str(item) for item in data if item]
                return separator.join(values) if values else np.nan
            if isinstance(data, str):
                data = json.loads(data.replace("'", '"'))
                if isinstance(data, list):
                    values = [str(item) for item in data if item]
                    return separator.join(values) if values else np.nan
            return np.nan
        except:
            return np.nan
    
    def _convert_datatypes(self):
        print("Step 5: Converting datatypes...")
        numeric_cols = ['budget', 'id', 'popularity', 'revenue', 'runtime', 
                       'vote_count', 'vote_average']
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        if 'release_date' in self.df.columns:
            self.df['release_date'] = pd.to_datetime(self.df['release_date'], errors='coerce')
    
    def _handle_unrealistic_values(self):
        print("Step 6: Handling unrealistic values...")
        for col in ['budget', 'revenue', 'runtime']:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(0, np.nan)
        if 'budget' in self.df.columns:
            self.df['budget_musd'] = self.df['budget'] / 1_000_000
            self.df.drop(columns=['budget'], inplace=True)
        if 'revenue' in self.df.columns:
            self.df['revenue_musd'] = self.df['revenue'] / 1_000_000
            self.df.drop(columns=['revenue'], inplace=True)
        if 'vote_count' in self.df.columns and 'vote_average' in self.df.columns:
            self.df.loc[self.df['vote_count'] == 0, 'vote_average'] = np.nan
        text_cols = ['overview', 'tagline']
        for col in text_cols:
            if col in self.df.columns:
                self.df[col] = self.df[col].replace(['No Data', 'no data', '', 'N/A'], np.nan)
    
    def _remove_duplicates(self):
        print("Step 7: Removing duplicates...")
        if 'id' in self.df.columns:
            self.df = self.df[self.df['id'].notna()]
        if 'title' in self.df.columns:
            self.df = self.df[self.df['title'].notna()]
        if 'id' in self.df.columns:
            self.df = self.df.drop_duplicates(subset=['id'], keep='first')
    
    def _filter_by_completeness(self):
        print("Step 8: Filtering by data completeness...")
        initial_count = len(self.df)
        self.df = self.df[self.df.notna().sum(axis=1) >= 10]
        removed = initial_count - len(self.df)
        print(f"  Removed {removed} rows with insufficient data")
    
    def _filter_released_movies(self):
        print("Step 9: Filtering for released movies...")
        if 'status' in self.df.columns:
            initial_count = len(self.df)
            self.df = self.df[self.df['status'] == 'Released']
            self.df.drop(columns=['status'], inplace=True)
            removed = initial_count - len(self.df)
            print(f"  Removed {removed} non-released movies")
    
    def _reorder_and_finalize(self):
        print("Steps 10-11: Reordering columns and resetting index...")
        desired_order = [
            'id', 'title', 'tagline', 'release_date', 'genres', 'belongs_to_collection',
            'original_language', 'budget_musd', 'revenue_musd', 'production_companies',
            'production_countries', 'vote_count', 'vote_average', 'popularity', 'runtime',
            'overview', 'spoken_languages', 'poster_path', 'cast', 'cast_size', 
            'director', 'crew_size'
        ]
        existing_order = [col for col in desired_order if col in self.df.columns]
        remaining_cols = [col for col in self.df.columns if col not in existing_order]
        final_order = existing_order + remaining_cols
        self.df = self.df[final_order]
        self.df.reset_index(drop=True, inplace=True)
