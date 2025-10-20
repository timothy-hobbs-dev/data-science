"""
Visualization Module
Creates visualizations for movie data analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional


class MovieVisualizer:
    """Creates visualizations for movie data"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the visualizer
        
        Args:
            df: Cleaned movie DataFrame with calculated fields
        """
        self.df = df.copy()
        
        # Set default style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10
    
    def plot_revenue_vs_budget(self, save_path: Optional[str] = None):
        """Plot Revenue vs Budget with trend line"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Filter out rows with missing values
        df_plot = self.df[['budget_musd', 'revenue_musd']].dropna()
        
        # Create scatter plot
        ax.scatter(df_plot['budget_musd'], df_plot['revenue_musd'], 
                  alpha=0.6, s=100, edgecolors='k', linewidth=0.5)
        
        # Add trend line
        if len(df_plot) > 1:
            z = np.polyfit(df_plot['budget_musd'], df_plot['revenue_musd'], 1)
            p = np.poly1d(z)
            ax.plot(df_plot['budget_musd'].sort_values(), 
                   p(df_plot['budget_musd'].sort_values()),
                   "r--", alpha=0.8, linewidth=2, label=f'Trend: y={z[0]:.2f}x+{z[1]:.2f}')
        
        # Add diagonal line (break-even)
        max_val = max(df_plot['budget_musd'].max(), df_plot['revenue_musd'].max())
        ax.plot([0, max_val], [0, max_val], 'g--', alpha=0.5, linewidth=1, label='Break-even')
        
        ax.set_xlabel('Budget (Million USD)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Revenue (Million USD)', fontsize=12, fontweight='bold')
        ax.set_title('Movie Revenue vs Budget', fontsize=14, fontweight='bold', pad=20)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_roi_by_genre(self, top_genres: int = 10, save_path: Optional[str] = None):
        """Plot ROI distribution by genre"""
        if 'genres' not in self.df.columns or 'roi' not in self.df.columns:
            print("Required columns not found")
            return None
        
        # Expand genres (split by |)
        df_genres = self.df[['genres', 'roi']].copy()
        df_genres = df_genres[df_genres['genres'].notna() & df_genres['roi'].notna()]
        
        # Split genres and create a row for each genre
        genre_data = []
        for _, row in df_genres.iterrows():
            genres = row['genres'].split('|')
            for genre in genres:
                genre_data.append({'genre': genre.strip(), 'roi': row['roi']})
        
        df_expanded = pd.DataFrame(genre_data)
        
        # Get top genres by count
        top_genre_list = df_expanded['genre'].value_counts().head(top_genres).index.tolist()
        df_top = df_expanded[df_expanded['genre'].isin(top_genre_list)]
        
        # Create box plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Sort by median ROI
        genre_order = df_top.groupby('genre')['roi'].median().sort_values(ascending=False).index
        
        sns.boxplot(data=df_top, x='genre', y='roi', order=genre_order, ax=ax, palette='Set2')
        
        ax.set_xlabel('Genre', fontsize=12, fontweight='bold')
        ax.set_ylabel('ROI (Return on Investment)', fontsize=12, fontweight='bold')
        ax.set_title('ROI Distribution by Genre (Top 10)', fontsize=14, fontweight='bold', pad=20)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_popularity_vs_rating(self, save_path: Optional[str] = None):
        """Plot Popularity vs Rating"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Filter out rows with missing values
        df_plot = self.df[['popularity', 'vote_average', 'vote_count']].dropna()
        
        # Create scatter plot with size based on vote count
        scatter = ax.scatter(df_plot['vote_average'], df_plot['popularity'],
                           s=df_plot['vote_count']/10, alpha=0.6, 
                           c=df_plot['vote_average'], cmap='viridis',
                           edgecolors='k', linewidth=0.5)
        
        ax.set_xlabel('Rating (Vote Average)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Popularity', fontsize=12, fontweight='bold')
        ax.set_title('Movie Popularity vs Rating\n(Bubble size = vote count)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Rating', fontsize=11)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_yearly_trends(self, save_path: Optional[str] = None):
        """Plot yearly trends in box office performance"""
        if 'release_date' not in self.df.columns:
            print("release_date column not found")
            return None
        
        # Extract year
        df_yearly = self.df.copy()
        df_yearly['year'] = pd.to_datetime(df_yearly['release_date'], errors='coerce').dt.year
        df_yearly = df_yearly[df_yearly['year'].notna()]
        
        # Group by year
        yearly_stats = df_yearly.groupby('year').agg({
            'revenue_musd': 'mean',
            'budget_musd': 'mean',
            'vote_average': 'mean',
            'id': 'count'
        }).reset_index()
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Plot 1: Average Revenue
        axes[0, 0].plot(yearly_stats['year'], yearly_stats['revenue_musd'], 
                       marker='o', linewidth=2, markersize=6, color='green')
        axes[0, 0].set_xlabel('Year', fontweight='bold')
        axes[0, 0].set_ylabel('Avg Revenue (M USD)', fontweight='bold')
        axes[0, 0].set_title('Average Revenue Over Time', fontweight='bold', pad=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Average Budget
        axes[0, 1].plot(yearly_stats['year'], yearly_stats['budget_musd'], 
                       marker='s', linewidth=2, markersize=6, color='blue')
        axes[0, 1].set_xlabel('Year', fontweight='bold')
        axes[0, 1].set_ylabel('Avg Budget (M USD)', fontweight='bold')
        axes[0, 1].set_title('Average Budget Over Time', fontweight='bold', pad=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Average Rating
        axes[1, 0].plot(yearly_stats['year'], yearly_stats['vote_average'], 
                       marker='^', linewidth=2, markersize=6, color='orange')
        axes[1, 0].set_xlabel('Year', fontweight='bold')
        axes[1, 0].set_ylabel('Avg Rating', fontweight='bold')
        axes[1, 0].set_title('Average Rating Over Time', fontweight='bold', pad=10)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Number of Movies
        axes[1, 1].bar(yearly_stats['year'], yearly_stats['id'], color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('Year', fontweight='bold')
        axes[1, 1].set_ylabel('Number of Movies', fontweight='bold')
        axes[1, 1].set_title('Movie Count by Year', fontweight='bold', pad=10)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Yearly Box Office Trends', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_franchise_vs_standalone(self, comparison_df: pd.DataFrame, 
                                     save_path: Optional[str] = None):
        """Plot franchise vs standalone movie comparison"""
        if comparison_df.empty:
            print("Comparison data is empty")
            return None
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        # Prepare data
        categories = comparison_df.index.tolist()
        x = np.arange(len(categories))
        width = 0.35
        
        metrics = [
            ('revenue_musd_mean', 'Average Revenue (M USD)'),
            ('revenue_musd_median', 'Median Revenue (M USD)'),
            ('roi_mean', 'Average ROI'),
            ('budget_musd_mean', 'Average Budget (M USD)'),
            ('popularity_mean', 'Average Popularity'),
            ('vote_average_mean', 'Average Rating')
        ]
        
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
        
        for idx, (metric, title) in enumerate(metrics):
            if metric in comparison_df.columns:
                values = comparison_df[metric].values
                axes[idx].bar(x, values, width=0.6, color=colors[idx], alpha=0.8)
                axes[idx].set_xticks(x)
                axes[idx].set_xticklabels(categories)
                axes[idx].set_title(title, fontweight='bold', pad=10)
                axes[idx].grid(True, alpha=0.3, axis='y')
                
                # Add value labels on bars
                for i, v in enumerate(values):
                    axes[idx].text(i, v, f'{v:.2f}', ha='center', va='bottom', fontweight='bold')
        
        plt.suptitle('Franchise vs Standalone Movie Performance', 
                    fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_all_visualizations(self, output_dir: str = 'visualizations'):
        """Create all visualizations and save them"""
        import os
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print("Creating visualizations...")
        
        # Create each visualization
        print("  1. Revenue vs Budget...")
        self.plot_revenue_vs_budget(f'{output_dir}/revenue_vs_budget.png')
        plt.close()
        
        print("  2. ROI by Genre...")
        self.plot_roi_by_genre(save_path=f'{output_dir}/roi_by_genre.png')
        plt.close()
        
        print("  3. Popularity vs Rating...")
        self.plot_popularity_vs_rating(f'{output_dir}/popularity_vs_rating.png')
        plt.close()
        
        print("  4. Yearly Trends...")
        self.plot_yearly_trends(f'{output_dir}/yearly_trends.png')
        plt.close()
        
        print(f"All visualizations saved to '{output_dir}/' directory")


