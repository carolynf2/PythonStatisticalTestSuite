import numpy as np
import pandas as pd
from scipy import stats
from typing import Optional, Union
from ...core.data_structures import TestResult
from ...core.assumption_checker import AssumptionChecker


class TTestAnalyzer:
    """Performs various t-tests with assumption checking."""

    def __init__(self, alpha: float = 0.05, assumption_checker: Optional[AssumptionChecker] = None):
        """
        Initialize t-test analyzer.

        Parameters:
        -----------
        alpha : float
            Significance level
        assumption_checker : AssumptionChecker, optional
            Instance for checking assumptions
        """
        self.alpha = alpha
        self.assumption_checker = assumption_checker or AssumptionChecker(alpha)

    def one_sample_ttest(self, data: pd.Series, population_mean: float,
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
            Alternative hypothesis: 'two-sided', 'greater', 'less'

        Returns:
        --------
        TestResult : Test results including assumptions
        """
        data_clean = data.dropna()
        n = len(data_clean)

        if n < 2:
            raise ValueError("Need at least 2 observations for one-sample t-test")

        # Perform the test
        statistic, p_value = stats.ttest_1samp(data_clean, population_mean,
                                             alternative=alternative)

        # Check assumptions
        assumptions = self.assumption_checker.check_all_assumptions([data_clean], 't_test_one')
        assumptions_met = all(result.assumption_met for result in assumptions.values())

        # Calculate effect size (Cohen's d)
        sample_mean = data_clean.mean()
        sample_std = data_clean.std(ddof=1)
        cohens_d = (sample_mean - population_mean) / sample_std

        # Confidence interval for the mean difference
        se = sample_std / np.sqrt(n)
        t_critical = stats.t.ppf(1 - self.alpha/2, n-1)
        margin_error = t_critical * se
        ci_lower = (sample_mean - population_mean) - margin_error
        ci_upper = (sample_mean - population_mean) + margin_error
        confidence_interval = (ci_lower, ci_upper)

        # Interpretation
        interpretation = self._interpret_one_sample_result(
            p_value, sample_mean, population_mean, cohens_d, alternative
        )

        return TestResult(
            test_name="One-sample t-test",
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=n-1,
            effect_size=cohens_d,
            effect_size_name="Cohen's d",
            confidence_interval=confidence_interval,
            interpretation=interpretation,
            assumptions_met=assumptions_met,
            assumptions_details=assumptions,
            sample_size=n,
            power=None  # Would require additional calculation
        )

    def independent_ttest(self, group1: pd.Series, group2: pd.Series,
                         equal_var: Optional[bool] = None,
                         alternative: str = 'two-sided') -> TestResult:
        """
        Perform independent samples t-test.

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data for the two groups
        equal_var : bool, optional
            Whether to assume equal variances (if None, will be determined by Levene's test)
        alternative : str
            Alternative hypothesis: 'two-sided', 'greater', 'less'

        Returns:
        --------
        TestResult : Test results including assumptions
        """
        group1_clean = group1.dropna()
        group2_clean = group2.dropna()
        n1, n2 = len(group1_clean), len(group2_clean)

        if n1 < 2 or n2 < 2:
            raise ValueError("Need at least 2 observations per group")

        # Check assumptions first
        assumptions = self.assumption_checker.check_all_assumptions(
            [group1_clean, group2_clean], 't_test_independent'
        )

        # Determine whether to assume equal variances
        if equal_var is None:
            equal_var = assumptions['equal_variances'].assumption_met

        # Perform the test
        statistic, p_value = stats.ttest_ind(group1_clean, group2_clean,
                                           equal_var=equal_var,
                                           alternative=alternative)

        assumptions_met = all(result.assumption_met for result in assumptions.values())

        # Calculate effect size (Cohen's d)
        mean1, mean2 = group1_clean.mean(), group2_clean.mean()
        if equal_var:
            pooled_std = np.sqrt(((n1-1)*group1_clean.var() + (n2-1)*group2_clean.var()) / (n1+n2-2))
            cohens_d = (mean1 - mean2) / pooled_std
        else:
            cohens_d = (mean1 - mean2) / np.sqrt((group1_clean.var() + group2_clean.var()) / 2)

        # Confidence interval for mean difference
        mean_diff = mean1 - mean2
        if equal_var:
            se = pooled_std * np.sqrt(1/n1 + 1/n2)
            df = n1 + n2 - 2
        else:
            se = np.sqrt(group1_clean.var()/n1 + group2_clean.var()/n2)
            df = (group1_clean.var()/n1 + group2_clean.var()/n2)**2 / \
                 ((group1_clean.var()/n1)**2/(n1-1) + (group2_clean.var()/n2)**2/(n2-1))

        t_critical = stats.t.ppf(1 - self.alpha/2, df)
        margin_error = t_critical * se
        confidence_interval = (mean_diff - margin_error, mean_diff + margin_error)

        # Interpretation
        interpretation = self._interpret_independent_result(
            p_value, mean1, mean2, cohens_d, equal_var, alternative
        )

        return TestResult(
            test_name=f"Independent t-test ({'equal' if equal_var else 'unequal'} variances)",
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=df,
            effect_size=cohens_d,
            effect_size_name="Cohen's d",
            confidence_interval=confidence_interval,
            interpretation=interpretation,
            assumptions_met=assumptions_met,
            assumptions_details=assumptions,
            sample_size=n1 + n2,
            power=None
        )

    def paired_ttest(self, before: pd.Series, after: pd.Series,
                    alternative: str = 'two-sided') -> TestResult:
        """
        Perform paired samples t-test.

        Parameters:
        -----------
        before, after : pd.Series
            Paired observations
        alternative : str
            Alternative hypothesis: 'two-sided', 'greater', 'less'

        Returns:
        --------
        TestResult : Test results including assumptions
        """
        if len(before) != len(after):
            raise ValueError("Before and after data must have the same length")

        # Calculate differences, removing pairs where either value is missing
        valid_pairs = ~(before.isna() | after.isna())
        before_clean = before[valid_pairs]
        after_clean = after[valid_pairs]
        differences = after_clean - before_clean
        n = len(differences)

        if n < 2:
            raise ValueError("Need at least 2 valid pairs for paired t-test")

        # Perform the test
        statistic, p_value = stats.ttest_rel(after_clean, before_clean,
                                           alternative=alternative)

        # Check assumptions (on the differences)
        assumptions = self.assumption_checker.check_all_assumptions([differences], 't_test_paired')
        assumptions_met = all(result.assumption_met for result in assumptions.values())

        # Calculate effect size (Cohen's d for paired samples)
        mean_diff = differences.mean()
        std_diff = differences.std(ddof=1)
        cohens_d = mean_diff / std_diff

        # Confidence interval for mean difference
        se = std_diff / np.sqrt(n)
        t_critical = stats.t.ppf(1 - self.alpha/2, n-1)
        margin_error = t_critical * se
        confidence_interval = (mean_diff - margin_error, mean_diff + margin_error)

        # Interpretation
        interpretation = self._interpret_paired_result(
            p_value, mean_diff, cohens_d, alternative
        )

        return TestResult(
            test_name="Paired t-test",
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=n-1,
            effect_size=cohens_d,
            effect_size_name="Cohen's d",
            confidence_interval=confidence_interval,
            interpretation=interpretation,
            assumptions_met=assumptions_met,
            assumptions_details=assumptions,
            sample_size=n,
            power=None
        )

    def _interpret_one_sample_result(self, p_value: float, sample_mean: float,
                                   population_mean: float, cohens_d: float,
                                   alternative: str) -> str:
        """Generate interpretation for one-sample t-test."""
        is_significant = p_value < self.alpha
        effect_magnitude = self._interpret_cohens_d(abs(cohens_d))

        if is_significant:
            direction = "significantly different from" if alternative == 'two-sided' else \
                       "significantly greater than" if alternative == 'greater' else \
                       "significantly less than"
            return f"The sample mean ({sample_mean:.3f}) is {direction} the hypothesized " \
                   f"population mean ({population_mean}). Effect size: {effect_magnitude}."
        else:
            return f"No significant difference found between sample mean ({sample_mean:.3f}) " \
                   f"and hypothesized population mean ({population_mean})."

    def _interpret_independent_result(self, p_value: float, mean1: float, mean2: float,
                                    cohens_d: float, equal_var: bool, alternative: str) -> str:
        """Generate interpretation for independent t-test."""
        is_significant = p_value < self.alpha
        effect_magnitude = self._interpret_cohens_d(abs(cohens_d))
        var_assumption = "with equal variances assumed" if equal_var else "with unequal variances"

        if is_significant:
            direction = "significantly different" if alternative == 'two-sided' else \
                       "Group 1 significantly greater than Group 2" if alternative == 'greater' else \
                       "Group 1 significantly less than Group 2"
            return f"Groups are {direction} ({var_assumption}). " \
                   f"Mean difference: {mean1 - mean2:.3f}. Effect size: {effect_magnitude}."
        else:
            return f"No significant difference between groups ({var_assumption}). " \
                   f"Mean difference: {mean1 - mean2:.3f}."

    def _interpret_paired_result(self, p_value: float, mean_diff: float,
                               cohens_d: float, alternative: str) -> str:
        """Generate interpretation for paired t-test."""
        is_significant = p_value < self.alpha
        effect_magnitude = self._interpret_cohens_d(abs(cohens_d))

        if is_significant:
            direction = "significant change" if alternative == 'two-sided' else \
                       "significant increase" if alternative == 'greater' else \
                       "significant decrease"
            return f"There was a {direction} between paired observations. " \
                   f"Mean change: {mean_diff:.3f}. Effect size: {effect_magnitude}."
        else:
            return f"No significant change between paired observations. Mean change: {mean_diff:.3f}."

    def _interpret_cohens_d(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        if cohens_d < 0.2:
            return "negligible"
        elif cohens_d < 0.5:
            return "small"
        elif cohens_d < 0.8:
            return "medium"
        else:
            return "large"