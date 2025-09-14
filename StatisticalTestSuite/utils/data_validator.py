import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
import warnings
from ..core.data_structures import DataSummary


class DataValidator:
    """Validates and preprocesses data for statistical analysis."""

    def __init__(self, missing_strategy: str = 'warn', outlier_method: str = 'iqr'):
        """
        Initialize the data validator.

        Parameters:
        -----------
        missing_strategy : str
            How to handle missing data: 'ignore', 'warn', 'error'
        outlier_method : str
            Method for outlier detection: 'iqr', 'zscore', 'modified_zscore'
        """
        self.missing_strategy = missing_strategy
        self.outlier_method = outlier_method

    def validate_data(self, data: Union[pd.DataFrame, pd.Series],
                     min_samples: int = 3) -> DataSummary:
        """
        Validate input data and return summary.

        Parameters:
        -----------
        data : pd.DataFrame or pd.Series
            Input data to validate
        min_samples : int
            Minimum required sample size

        Returns:
        --------
        DataSummary : Summary of data characteristics
        """
        if isinstance(data, pd.Series):
            data = data.to_frame()

        n_observations = len(data)
        if n_observations < min_samples:
            raise ValueError(f"Insufficient sample size: {n_observations} < {min_samples}")

        missing_values = data.isnull().sum().sum()
        if missing_values > 0:
            self._handle_missing_data(missing_values, n_observations)

        data_types = {col: str(data[col].dtype) for col in data.columns}
        outliers = self._detect_outliers(data)
        summary_stats = self._calculate_summary_stats(data)

        return DataSummary(
            n_observations=n_observations,
            n_groups=None,
            missing_values=missing_values,
            data_types=data_types,
            outliers_detected=len(outliers),
            summary_stats=summary_stats
        )

    def validate_groups(self, data: pd.Series, groups: pd.Series,
                       min_per_group: int = 2) -> DataSummary:
        """
        Validate grouped data.

        Parameters:
        -----------
        data : pd.Series
            Dependent variable data
        groups : pd.Series
            Group labels
        min_per_group : int
            Minimum samples required per group

        Returns:
        --------
        DataSummary : Summary with group information
        """
        if len(data) != len(groups):
            raise ValueError("Data and groups must have the same length")

        group_counts = groups.value_counts()
        n_groups = len(group_counts)

        if group_counts.min() < min_per_group:
            raise ValueError(f"Some groups have fewer than {min_per_group} observations")

        summary = self.validate_data(data.to_frame(), min_samples=min_per_group)
        summary.n_groups = n_groups
        summary.summary_stats['group_counts'] = group_counts.to_dict()

        return summary

    def clean_data(self, data: Union[pd.DataFrame, pd.Series],
                   remove_outliers: bool = False) -> Union[pd.DataFrame, pd.Series]:
        """
        Clean the input data.

        Parameters:
        -----------
        data : pd.DataFrame or pd.Series
            Data to clean
        remove_outliers : bool
            Whether to remove detected outliers

        Returns:
        --------
        Cleaned data
        """
        if isinstance(data, pd.Series):
            was_series = True
            data = data.to_frame()
        else:
            was_series = False

        # Remove missing values
        data_cleaned = data.dropna()

        # Remove outliers if requested
        if remove_outliers:
            outliers = self._detect_outliers(data_cleaned)
            if outliers:
                data_cleaned = data_cleaned.drop(outliers)

        return data_cleaned.iloc[:, 0] if was_series else data_cleaned

    def _handle_missing_data(self, missing_count: int, total_count: int):
        """Handle missing data according to strategy."""
        missing_pct = (missing_count / total_count) * 100
        message = f"Found {missing_count} missing values ({missing_pct:.1f}%)"

        if self.missing_strategy == 'error':
            raise ValueError(message)
        elif self.missing_strategy == 'warn':
            warnings.warn(message)

    def _detect_outliers(self, data: pd.DataFrame) -> List[int]:
        """Detect outliers using specified method."""
        outliers = []

        for col in data.select_dtypes(include=[np.number]).columns:
            series = data[col].dropna()

            if self.outlier_method == 'iqr':
                outliers.extend(self._iqr_outliers(series))
            elif self.outlier_method == 'zscore':
                outliers.extend(self._zscore_outliers(series))
            elif self.outlier_method == 'modified_zscore':
                outliers.extend(self._modified_zscore_outliers(series))

        return list(set(outliers))

    def _iqr_outliers(self, series: pd.Series, multiplier: float = 1.5) -> List[int]:
        """Detect outliers using IQR method."""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR

        return series[(series < lower_bound) | (series > upper_bound)].index.tolist()

    def _zscore_outliers(self, series: pd.Series, threshold: float = 3.0) -> List[int]:
        """Detect outliers using Z-score method."""
        z_scores = np.abs((series - series.mean()) / series.std())
        return series[z_scores > threshold].index.tolist()

    def _modified_zscore_outliers(self, series: pd.Series, threshold: float = 3.5) -> List[int]:
        """Detect outliers using modified Z-score method."""
        median = series.median()
        mad = np.median(np.abs(series - median))
        modified_z_scores = 0.6745 * (series - median) / mad
        return series[np.abs(modified_z_scores) > threshold].index.tolist()

    def _calculate_summary_stats(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate summary statistics for the data."""
        stats = {}

        for col in data.columns:
            if data[col].dtype in ['int64', 'float64']:
                col_stats = {
                    'mean': data[col].mean(),
                    'std': data[col].std(),
                    'median': data[col].median(),
                    'min': data[col].min(),
                    'max': data[col].max(),
                    'count': data[col].count()
                }
            else:
                col_stats = {
                    'unique_values': data[col].nunique(),
                    'most_common': data[col].mode().iloc[0] if not data[col].empty else None,
                    'count': data[col].count()
                }
            stats[col] = col_stats

        return stats