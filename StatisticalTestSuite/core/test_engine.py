import pandas as pd
import numpy as np
from typing import List, Optional, Union, Dict, Any
import warnings

from .data_structures import TestResult, DataSummary
from .assumption_checker import AssumptionChecker
from .effect_size import EffectSizeCalculator
from ..utils.data_validator import DataValidator
from ..tests.parametric import TTestAnalyzer


class StatisticalTestSuite:
    """
    Main class for automated statistical testing with assumption checking.
    """

    def __init__(self, alpha: float = 0.05, power: float = 0.8,
                 missing_strategy: str = 'warn', outlier_method: str = 'iqr'):
        """
        Initialize the Statistical Test Suite.

        Parameters:
        -----------
        alpha : float
            Significance level (default: 0.05)
        power : float
            Desired statistical power (default: 0.8)
        missing_strategy : str
            How to handle missing data: 'ignore', 'warn', 'error'
        outlier_method : str
            Method for outlier detection: 'iqr', 'zscore', 'modified_zscore'
        """
        self.alpha = alpha
        self.power = power

        # Initialize components
        self.data_validator = DataValidator(missing_strategy, outlier_method)
        self.assumption_checker = AssumptionChecker(alpha)
        self.effect_calculator = EffectSizeCalculator()

        # Initialize test analyzers
        self.t_test_analyzer = TTestAnalyzer(alpha, self.assumption_checker)

    def auto_test(self, data: pd.DataFrame, target_col: str,
                 group_cols: Optional[List[str]] = None,
                 test_type: str = 'auto') -> TestResult:
        """
        Automatically select and run appropriate statistical test.

        Parameters:
        -----------
        data : pd.DataFrame
            Input data
        target_col : str
            Name of the dependent variable column
        group_cols : List[str], optional
            Names of grouping variable columns
        test_type : str
            Specific test type or 'auto' for automatic selection

        Returns:
        --------
        TestResult : Results of the statistical test
        """
        if target_col not in data.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")

        target_data = data[target_col].dropna()

        if group_cols is None:
            # Single sample test
            if test_type == 'auto':
                test_type = 'one_sample_t'

            if test_type == 'one_sample_t':
                population_mean = target_data.mean()  # Default comparison
                return self.t_test_one_sample(target_data, population_mean)

        elif len(group_cols) == 1:
            # One grouping variable
            group_col = group_cols[0]
            if group_col not in data.columns:
                raise ValueError(f"Group column '{group_col}' not found in data")

            groups = data[group_col].dropna()
            unique_groups = groups.nunique()

            if unique_groups == 2:
                # Two groups
                if test_type == 'auto':
                    test_type = 'independent_t'

                if test_type == 'independent_t':
                    return self.t_test_independent_from_dataframe(data, target_col, group_col)

            elif unique_groups > 2:
                # Multiple groups - would implement ANOVA here
                raise NotImplementedError("ANOVA not yet implemented")

        raise ValueError(f"Cannot determine appropriate test for given data structure")

    def t_test_one_sample(self, data: pd.Series, population_mean: float,
                         alternative: str = 'two-sided') -> TestResult:
        """
        Perform one-sample t-test.

        Parameters:
        -----------
        data : pd.Series
            Sample data
        population_mean : float
            Hypothesized population mean
        alternative : str
            Alternative hypothesis

        Returns:
        --------
        TestResult : Test results
        """
        # Validate data
        summary = self.data_validator.validate_data(data)

        # Perform test
        result = self.t_test_analyzer.one_sample_ttest(data, population_mean, alternative)

        return result

    def t_test_independent(self, group1: pd.Series, group2: pd.Series,
                          equal_var: Optional[bool] = None,
                          alternative: str = 'two-sided') -> TestResult:
        """
        Perform independent samples t-test.

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data for the two groups
        equal_var : bool, optional
            Whether to assume equal variances
        alternative : str
            Alternative hypothesis

        Returns:
        --------
        TestResult : Test results
        """
        # Validate data
        summary1 = self.data_validator.validate_data(group1)
        summary2 = self.data_validator.validate_data(group2)

        # Perform test
        result = self.t_test_analyzer.independent_ttest(group1, group2, equal_var, alternative)

        return result

    def t_test_independent_from_dataframe(self, data: pd.DataFrame,
                                        value_col: str, group_col: str,
                                        equal_var: Optional[bool] = None,
                                        alternative: str = 'two-sided') -> TestResult:
        """
        Perform independent t-test from DataFrame format.

        Parameters:
        -----------
        data : pd.DataFrame
            Input data
        value_col : str
            Name of the value column
        group_col : str
            Name of the group column
        equal_var : bool, optional
            Whether to assume equal variances
        alternative : str
            Alternative hypothesis

        Returns:
        --------
        TestResult : Test results
        """
        # Extract groups
        groups = data[group_col].unique()
        if len(groups) != 2:
            raise ValueError(f"Expected 2 groups, found {len(groups)}")

        group1_data = data[data[group_col] == groups[0]][value_col]
        group2_data = data[data[group_col] == groups[1]][value_col]

        return self.t_test_independent(group1_data, group2_data, equal_var, alternative)

    def t_test_paired(self, before: pd.Series, after: pd.Series,
                     alternative: str = 'two-sided') -> TestResult:
        """
        Perform paired samples t-test.

        Parameters:
        -----------
        before, after : pd.Series
            Paired observations
        alternative : str
            Alternative hypothesis

        Returns:
        --------
        TestResult : Test results
        """
        # Validate paired data
        if len(before) != len(after):
            raise ValueError("Before and after data must have the same length")

        # Perform test
        result = self.t_test_analyzer.paired_ttest(before, after, alternative)

        return result

    def check_assumptions(self, data: pd.Series, test_type: str,
                         groups: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Check statistical assumptions for specified test.

        Parameters:
        -----------
        data : pd.Series
            Data to check assumptions for
        test_type : str
            Type of statistical test
        groups : pd.Series, optional
            Group labels for multi-group tests

        Returns:
        --------
        Dict : Assumption test results
        """
        if groups is not None:
            # Multi-group test
            group_data = []
            for group in groups.unique():
                group_subset = data[groups == group].dropna()
                group_data.append(group_subset)

            return self.assumption_checker.check_all_assumptions(group_data, test_type)
        else:
            # Single group test
            return self.assumption_checker.check_all_assumptions([data], test_type)

    def calculate_effect_size(self, test_result: TestResult,
                            data: Union[pd.Series, pd.DataFrame]) -> float:
        """
        Calculate appropriate effect size for test result.

        Parameters:
        -----------
        test_result : TestResult
            Results from statistical test
        data : pd.Series or pd.DataFrame
            Original data used in the test

        Returns:
        --------
        float : Effect size value
        """
        # Effect size is already calculated in the test result
        return test_result.effect_size

    def correct_multiple_comparisons(self, p_values: List[float],
                                   method: str = 'holm') -> List[float]:
        """
        Apply multiple comparison correction.

        Parameters:
        -----------
        p_values : List[float]
            List of p-values to correct
        method : str
            Correction method: 'bonferroni', 'holm', 'benjamini_hochberg', 'sidak'

        Returns:
        --------
        List[float] : Corrected p-values
        """
        p_values = np.array(p_values)
        n = len(p_values)

        if method == 'bonferroni':
            return np.minimum(p_values * n, 1.0).tolist()

        elif method == 'holm':
            # Holm-Bonferroni step-down method
            sorted_indices = np.argsort(p_values)
            sorted_p = p_values[sorted_indices]
            corrected = np.zeros_like(p_values)

            for i in range(n):
                correction_factor = n - i
                corrected[sorted_indices[i]] = min(sorted_p[i] * correction_factor, 1.0)

                # Ensure monotonicity
                if i > 0:
                    corrected[sorted_indices[i]] = max(
                        corrected[sorted_indices[i]],
                        corrected[sorted_indices[i-1]]
                    )

            return corrected.tolist()

        elif method == 'benjamini_hochberg':
            # Benjamini-Hochberg FDR control
            sorted_indices = np.argsort(p_values)
            sorted_p = p_values[sorted_indices]
            corrected = np.zeros_like(p_values)

            for i in range(n-1, -1, -1):
                rank = i + 1
                corrected[sorted_indices[i]] = min(sorted_p[i] * n / rank, 1.0)

                # Ensure monotonicity
                if i < n - 1:
                    corrected[sorted_indices[i]] = min(
                        corrected[sorted_indices[i]],
                        corrected[sorted_indices[i+1]]
                    )

            return corrected.tolist()

        elif method == 'sidak':
            return (1 - (1 - p_values) ** n).tolist()

        else:
            raise ValueError(f"Unknown correction method: {method}")

    def get_test_recommendations(self, data: pd.DataFrame, target_col: str,
                               group_cols: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Get recommendations for appropriate statistical tests.

        Parameters:
        -----------
        data : pd.DataFrame
            Input data
        target_col : str
            Name of the dependent variable
        group_cols : List[str], optional
            Names of grouping variables

        Returns:
        --------
        Dict : Test recommendations and data summary
        """
        target_data = data[target_col].dropna()
        recommendations = {
            'data_summary': self.data_validator.validate_data(target_data),
            'recommended_tests': [],
            'alternative_tests': [],
            'assumptions_to_check': []
        }

        # Determine data structure
        if group_cols is None:
            # Single sample
            recommendations['recommended_tests'].append('one_sample_t_test')
            recommendations['alternative_tests'].extend(['wilcoxon_signed_rank', 'sign_test'])
            recommendations['assumptions_to_check'].extend(['normality', 'independence'])

        elif len(group_cols) == 1:
            group_col = group_cols[0]
            n_groups = data[group_col].nunique()

            if n_groups == 2:
                # Two groups
                recommendations['recommended_tests'].append('independent_t_test')
                recommendations['alternative_tests'].extend(['mann_whitney_u', 'welch_t_test'])
                recommendations['assumptions_to_check'].extend(['normality', 'equal_variances', 'independence'])

            elif n_groups > 2:
                # Multiple groups
                recommendations['recommended_tests'].append('one_way_anova')
                recommendations['alternative_tests'].extend(['kruskal_wallis', 'welch_anova'])
                recommendations['assumptions_to_check'].extend(['normality', 'equal_variances', 'independence'])

        return recommendations

    def summarize_results(self, results: List[TestResult]) -> Dict[str, Any]:
        """
        Summarize multiple test results.

        Parameters:
        -----------
        results : List[TestResult]
            List of test results to summarize

        Returns:
        --------
        Dict : Summary of results
        """
        summary = {
            'total_tests': len(results),
            'significant_results': sum(1 for r in results if r.p_value < self.alpha),
            'assumptions_met': sum(1 for r in results if r.assumptions_met),
            'effect_sizes': [r.effect_size for r in results if r.effect_size is not None],
            'p_values': [r.p_value for r in results]
        }

        summary['significance_rate'] = summary['significant_results'] / summary['total_tests'] * 100
        summary['assumption_compliance_rate'] = summary['assumptions_met'] / summary['total_tests'] * 100

        if summary['effect_sizes']:
            summary['mean_effect_size'] = np.mean(summary['effect_sizes'])
            summary['median_effect_size'] = np.median(summary['effect_sizes'])

        return summary