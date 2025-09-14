import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Union
from .data_structures import AssumptionResult


class AssumptionChecker:
    """Checks statistical assumptions for various tests."""

    def __init__(self, alpha: float = 0.05):
        """
        Initialize the assumption checker.

        Parameters:
        -----------
        alpha : float
            Significance level for assumption tests
        """
        self.alpha = alpha

    def check_normality(self, data: pd.Series, method: str = 'shapiro') -> AssumptionResult:
        """
        Test for normality in the data.

        Parameters:
        -----------
        data : pd.Series
            Data to test for normality
        method : str
            Test method: 'shapiro', 'anderson', 'ks', 'dagostino'

        Returns:
        --------
        AssumptionResult : Results of normality test
        """
        data_clean = data.dropna()
        n = len(data_clean)

        if n < 3:
            return AssumptionResult(
                assumption_name="Normality",
                test_used=method,
                statistic=np.nan,
                p_value=np.nan,
                assumption_met=False,
                violation_severity='severe',
                recommendation="Insufficient data for normality testing"
            )

        if method == 'shapiro':
            if n > 5000:
                method = 'anderson'  # Shapiro-Wilk not recommended for large samples
            else:
                statistic, p_value = stats.shapiro(data_clean)

        if method == 'anderson':
            result = stats.anderson(data_clean, dist='norm')
            statistic = result.statistic
            # Anderson-Darling doesn't return p-value, use critical values
            critical_value = result.critical_values[2]  # 5% significance level
            p_value = 0.05 if statistic > critical_value else 0.1  # Approximation

        elif method == 'ks':
            statistic, p_value = stats.kstest(data_clean, 'norm',
                                            args=(data_clean.mean(), data_clean.std()))

        elif method == 'dagostino':
            if n < 20:
                return self.check_normality(data, method='shapiro')
            statistic, p_value = stats.normaltest(data_clean)

        assumption_met = p_value > self.alpha
        severity = self._get_violation_severity(p_value)
        recommendation = self._get_normality_recommendation(assumption_met, n)

        return AssumptionResult(
            assumption_name="Normality",
            test_used=method,
            statistic=statistic,
            p_value=p_value,
            assumption_met=assumption_met,
            violation_severity=severity,
            recommendation=recommendation
        )

    def check_equal_variances(self, groups: List[pd.Series],
                            method: str = 'levene') -> AssumptionResult:
        """
        Test for equality of variances across groups.

        Parameters:
        -----------
        groups : List[pd.Series]
            List of data for each group
        method : str
            Test method: 'levene', 'bartlett', 'brown_forsythe'

        Returns:
        --------
        AssumptionResult : Results of equal variance test
        """
        if len(groups) < 2:
            raise ValueError("Need at least 2 groups for variance equality test")

        clean_groups = [group.dropna() for group in groups]

        if any(len(group) < 2 for group in clean_groups):
            return AssumptionResult(
                assumption_name="Equal Variances",
                test_used=method,
                statistic=np.nan,
                p_value=np.nan,
                assumption_met=False,
                violation_severity='severe',
                recommendation="Insufficient data in one or more groups"
            )

        if method == 'levene':
            statistic, p_value = stats.levene(*clean_groups, center='median')
        elif method == 'bartlett':
            statistic, p_value = stats.bartlett(*clean_groups)
        elif method == 'brown_forsythe':
            statistic, p_value = stats.levene(*clean_groups, center='trimmed')
        else:
            raise ValueError(f"Unknown method: {method}")

        assumption_met = p_value > self.alpha
        severity = self._get_violation_severity(p_value)
        recommendation = self._get_variance_recommendation(assumption_met, method)

        return AssumptionResult(
            assumption_name="Equal Variances",
            test_used=method,
            statistic=statistic,
            p_value=p_value,
            assumption_met=assumption_met,
            violation_severity=severity,
            recommendation=recommendation
        )

    def check_independence(self, data: pd.Series,
                         method: str = 'durbin_watson') -> AssumptionResult:
        """
        Test for independence of observations.

        Parameters:
        -----------
        data : pd.Series
            Data to test for independence
        method : str
            Test method: 'durbin_watson', 'runs_test'

        Returns:
        --------
        AssumptionResult : Results of independence test
        """
        data_clean = data.dropna()

        if method == 'durbin_watson':
            if len(data_clean) < 4:
                return AssumptionResult(
                    assumption_name="Independence",
                    test_used=method,
                    statistic=np.nan,
                    p_value=np.nan,
                    assumption_met=False,
                    violation_severity='severe',
                    recommendation="Insufficient data for Durbin-Watson test"
                )

            # Calculate Durbin-Watson statistic
            residuals = data_clean - data_clean.mean()
            diff = np.diff(residuals)
            statistic = np.sum(diff**2) / np.sum(residuals**2)

            # Rough p-value approximation (DW statistic near 2 indicates independence)
            if 1.5 <= statistic <= 2.5:
                p_value = 0.5  # No strong evidence of autocorrelation
            else:
                p_value = 0.01  # Strong evidence of autocorrelation

        elif method == 'runs_test':
            median_val = data_clean.median()
            runs, n1, n2 = self._runs_test(data_clean > median_val)
            expected_runs = (2 * n1 * n2) / (n1 + n2) + 1
            variance_runs = (2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) / \
                          ((n1 + n2)**2 * (n1 + n2 - 1))

            if variance_runs > 0:
                z_score = (runs - expected_runs) / np.sqrt(variance_runs)
                p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
                statistic = z_score
            else:
                statistic = np.nan
                p_value = np.nan

        assumption_met = p_value > self.alpha
        severity = self._get_violation_severity(p_value)
        recommendation = self._get_independence_recommendation(assumption_met)

        return AssumptionResult(
            assumption_name="Independence",
            test_used=method,
            statistic=statistic,
            p_value=p_value,
            assumption_met=assumption_met,
            violation_severity=severity,
            recommendation=recommendation
        )

    def check_all_assumptions(self, data: Union[pd.Series, List[pd.Series]],
                            test_type: str) -> Dict[str, AssumptionResult]:
        """
        Check all relevant assumptions for a given test type.

        Parameters:
        -----------
        data : pd.Series or List[pd.Series]
            Data to check assumptions for
        test_type : str
            Type of statistical test: 't_test', 'anova', 'mann_whitney', etc.

        Returns:
        --------
        Dict[str, AssumptionResult] : Dictionary of assumption test results
        """
        assumptions = {}

        if test_type in ['t_test_one', 't_test_paired']:
            if isinstance(data, list):
                data = data[0]
            assumptions['normality'] = self.check_normality(data)
            assumptions['independence'] = self.check_independence(data)

        elif test_type in ['t_test_independent', 'anova_oneway']:
            if not isinstance(data, list):
                raise ValueError("Independent group tests require list of groups")

            for i, group in enumerate(data):
                assumptions[f'normality_group_{i+1}'] = self.check_normality(group)

            assumptions['equal_variances'] = self.check_equal_variances(data)
            assumptions['independence'] = self.check_independence(pd.concat(data))

        elif test_type in ['mann_whitney', 'kruskal_wallis']:
            # Non-parametric tests have fewer assumptions
            if isinstance(data, list):
                assumptions['independence'] = self.check_independence(pd.concat(data))
            else:
                assumptions['independence'] = self.check_independence(data)

        return assumptions

    def _runs_test(self, binary_sequence: pd.Series) -> tuple:
        """Perform runs test for randomness."""
        runs = 1
        n1 = sum(binary_sequence)
        n2 = len(binary_sequence) - n1

        for i in range(1, len(binary_sequence)):
            if binary_sequence.iloc[i] != binary_sequence.iloc[i-1]:
                runs += 1

        return runs, n1, n2

    def _get_violation_severity(self, p_value: float) -> str:
        """Determine severity of assumption violation based on p-value."""
        if p_value > self.alpha:
            return 'none'
        elif p_value > self.alpha / 2:
            return 'mild'
        elif p_value > self.alpha / 10:
            return 'moderate'
        else:
            return 'severe'

    def _get_normality_recommendation(self, met: bool, n: int) -> str:
        """Get recommendation for normality assumption."""
        if met:
            return "Data appears normally distributed."
        else:
            if n >= 30:
                return "Consider using robust methods or rely on Central Limit Theorem."
            else:
                return "Consider non-parametric alternatives or data transformation."

    def _get_variance_recommendation(self, met: bool, method: str) -> str:
        """Get recommendation for equal variance assumption."""
        if met:
            return "Variances appear equal across groups."
        else:
            return "Consider Welch's t-test or robust ANOVA methods."

    def _get_independence_recommendation(self, met: bool) -> str:
        """Get recommendation for independence assumption."""
        if met:
            return "Observations appear independent."
        else:
            return "Consider mixed-effects models or time series methods."