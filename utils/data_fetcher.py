import requests
import pandas as pd
import time
from typing import List, Dict, Any
import os


class TMDBDataFetcher:
    
    BASE_URL = "https://api.themoviedb.org/3"
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {api_key}',
            'accept': 'application/json'
        })
        
    def fetch_movie_details(self, movie_id: int) -> Dict[str, Any]:
        url = f"{self.BASE_URL}/movie/{movie_id}"
        params = {
            'language': 'en-US',
            'append_to_response': 'credits'
        }
        
        try:
            response = self.session.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching movie ID {movie_id}: {e}")
            return None
    
    def fetch_multiple_movies(self, movie_ids: List[int], delay: float = 0.25) -> pd.DataFrame:
        movies_data = []
        
        print(f"Fetching data for {len(movie_ids)} movies...")
        for i, movie_id in enumerate(movie_ids, 1):
            print(f"Fetching movie {i}/{len(movie_ids)} (ID: {movie_id})...", end='\r')
            
            movie_data = self.fetch_movie_details(movie_id)
            
            if movie_data:
                if 'credits' in movie_data:
                    credits = movie_data.pop('credits')
                    cast = credits.get('cast', [])
                    movie_data['cast'] = [actor['name'] for actor in cast[:10]]
                    movie_data['cast_size'] = len(cast)
                    crew = credits.get('crew', [])
                    directors = [member['name'] for member in crew if member['job'] == 'Director']
                    movie_data['director'] = directors[0] if directors else None
                    movie_data['crew_size'] = len(crew)
                
                movies_data.append(movie_data)
            
            time.sleep(delay)
        
        print(f"\nSuccessfully fetched {len(movies_data)} movies.")
        df = pd.DataFrame(movies_data)
        return df
    
    def save_raw_data(self, df: pd.DataFrame, filepath: str = 'data/movies_raw.csv'):
        df.to_csv(filepath, index=False)
        print(f"Raw data saved to {filepath}")
    
    @staticmethod
    def load_raw_data(filepath: str = 'data/movies_raw.csv') -> pd.DataFrame:
        if os.path.exists(filepath):
            print(f"Loading raw data from {filepath}")
            return pd.read_csv(filepath)
        return None
