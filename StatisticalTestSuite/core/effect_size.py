import numpy as np
import pandas as pd
from scipy import stats
from typing import Union, List, Optional
import warnings


class EffectSizeCalculator:
    """Calculate various effect sizes for statistical tests."""

    @staticmethod
    def cohens_d(group1: pd.Series, group2: Optional[pd.Series] = None,
                population_mean: Optional[float] = None,
                pooled: bool = True) -> float:
        """
        Calculate Cohen's d effect size.

        Parameters:
        -----------
        group1 : pd.Series
            First group or paired differences
        group2 : pd.Series, optional
            Second group (for independent samples)
        population_mean : float, optional
            Population mean (for one-sample test)
        pooled : bool
            Whether to use pooled standard deviation

        Returns:
        --------
        float : Cohen's d
        """
        group1_clean = group1.dropna()

        if group2 is not None:
            # Independent samples
            group2_clean = group2.dropna()
            mean_diff = group1_clean.mean() - group2_clean.mean()

            if pooled:
                n1, n2 = len(group1_clean), len(group2_clean)
                pooled_std = np.sqrt(((n1-1)*group1_clean.var() + (n2-1)*group2_clean.var()) / (n1+n2-2))
                return mean_diff / pooled_std
            else:
                return mean_diff / np.sqrt((group1_clean.var() + group2_clean.var()) / 2)

        elif population_mean is not None:
            # One-sample test
            mean_diff = group1_clean.mean() - population_mean
            return mean_diff / group1_clean.std(ddof=1)

        else:
            # Paired samples (differences already calculated)
            return group1_clean.mean() / group1_clean.std(ddof=1)

    @staticmethod
    def hedges_g(group1: pd.Series, group2: Optional[pd.Series] = None,
                population_mean: Optional[float] = None) -> float:
        """
        Calculate Hedges' g (bias-corrected Cohen's d).

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data groups
        population_mean : float, optional
            Population mean for one-sample test

        Returns:
        --------
        float : Hedges' g
        """
        cohens_d = EffectSizeCalculator.cohens_d(group1, group2, population_mean)

        if group2 is not None:
            n1, n2 = len(group1.dropna()), len(group2.dropna())
            df = n1 + n2 - 2
        else:
            df = len(group1.dropna()) - 1

        # Bias correction factor
        j = 1 - (3 / (4 * df - 1))
        return cohens_d * j

    @staticmethod
    def glass_delta(group1: pd.Series, group2: pd.Series, control_group: int = 2) -> float:
        """
        Calculate Glass's Delta (uses control group SD only).

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data groups
        control_group : int
            Which group is the control (1 or 2)

        Returns:
        --------
        float : Glass's Delta
        """
        group1_clean = group1.dropna()
        group2_clean = group2.dropna()
        mean_diff = group1_clean.mean() - group2_clean.mean()

        if control_group == 2:
            control_std = group2_clean.std(ddof=1)
        else:
            control_std = group1_clean.std(ddof=1)

        return mean_diff / control_std

    @staticmethod
    def eta_squared(f_statistic: float, df_between: int, df_within: int) -> float:
        """
        Calculate eta-squared for ANOVA.

        Parameters:
        -----------
        f_statistic : float
            F-statistic from ANOVA
        df_between : int
            Between-groups degrees of freedom
        df_within : int
            Within-groups degrees of freedom

        Returns:
        --------
        float : Eta-squared
        """
        return (f_statistic * df_between) / (f_statistic * df_between + df_within)

    @staticmethod
    def omega_squared(f_statistic: float, df_between: int, df_within: int) -> float:
        """
        Calculate omega-squared (less biased than eta-squared).

        Parameters:
        -----------
        f_statistic : float
            F-statistic from ANOVA
        df_between : int
            Between-groups degrees of freedom
        df_within : int
            Within-groups degrees of freedom

        Returns:
        --------
        float : Omega-squared
        """
        return (f_statistic - 1) * df_between / (f_statistic * df_between + df_within + 1)

    @staticmethod
    def cohens_f(f_statistic: float, df_between: int, df_within: int) -> float:
        """
        Calculate Cohen's f for ANOVA.

        Parameters:
        -----------
        f_statistic : float
            F-statistic from ANOVA
        df_between : int
            Between-groups degrees of freedom
        df_within : int
            Within-groups degrees of freedom

        Returns:
        --------
        float : Cohen's f
        """
        eta_sq = EffectSizeCalculator.eta_squared(f_statistic, df_between, df_within)
        return np.sqrt(eta_sq / (1 - eta_sq))

    @staticmethod
    def r_from_t(t_statistic: float, df: float) -> float:
        """
        Calculate correlation coefficient r from t-statistic.

        Parameters:
        -----------
        t_statistic : float
            t-statistic
        df : float
            Degrees of freedom

        Returns:
        --------
        float : Correlation coefficient r
        """
        return t_statistic / np.sqrt(t_statistic**2 + df)

    @staticmethod
    def cliffs_delta(group1: pd.Series, group2: pd.Series) -> float:
        """
        Calculate Cliff's delta (non-parametric effect size).

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data groups

        Returns:
        --------
        float : Cliff's delta (-1 to 1)
        """
        group1_clean = group1.dropna()
        group2_clean = group2.dropna()

        n1, n2 = len(group1_clean), len(group2_clean)

        # Count pairs where group1 > group2, group1 < group2
        greater = 0
        less = 0

        for x in group1_clean:
            for y in group2_clean:
                if x > y:
                    greater += 1
                elif x < y:
                    less += 1

        return (greater - less) / (n1 * n2)

    @staticmethod
    def vargha_delaney_a(group1: pd.Series, group2: pd.Series) -> float:
        """
        Calculate Vargha and Delaney's A (probability of superiority).

        Parameters:
        -----------
        group1, group2 : pd.Series
            Data groups

        Returns:
        --------
        float : A statistic (0 to 1)
        """
        cliffs_d = EffectSizeCalculator.cliffs_delta(group1, group2)
        return (cliffs_d + 1) / 2

    @staticmethod
    def cohens_q(r1: float, r2: float) -> float:
        """
        Calculate Cohen's q for comparing correlations.

        Parameters:
        -----------
        r1, r2 : float
            Two correlation coefficients

        Returns:
        --------
        float : Cohen's q
        """
        def fisher_z(r):
            """Fisher z-transformation."""
            r = np.clip(r, -0.999, 0.999)  # Avoid division by zero
            return 0.5 * np.log((1 + r) / (1 - r))

        return fisher_z(r1) - fisher_z(r2)

    @staticmethod
    def interpret_effect_size(effect_size: float, effect_type: str) -> str:
        """
        Provide interpretation of effect size magnitude.

        Parameters:
        -----------
        effect_size : float
            The effect size value
        effect_type : str
            Type of effect size ('cohens_d', 'eta_squared', 'r', etc.)

        Returns:
        --------
        str : Interpretation of effect size
        """
        abs_effect = abs(effect_size)

        if effect_type in ['cohens_d', 'hedges_g', 'glass_delta']:
            if abs_effect < 0.2:
                return "negligible"
            elif abs_effect < 0.5:
                return "small"
            elif abs_effect < 0.8:
                return "medium"
            else:
                return "large"

        elif effect_type in ['eta_squared', 'omega_squared']:
            if abs_effect < 0.01:
                return "negligible"
            elif abs_effect < 0.06:
                return "small"
            elif abs_effect < 0.14:
                return "medium"
            else:
                return "large"

        elif effect_type == 'cohens_f':
            if abs_effect < 0.1:
                return "negligible"
            elif abs_effect < 0.25:
                return "small"
            elif abs_effect < 0.4:
                return "medium"
            else:
                return "large"

        elif effect_type == 'r':
            if abs_effect < 0.1:
                return "negligible"
            elif abs_effect < 0.3:
                return "small"
            elif abs_effect < 0.5:
                return "medium"
            else:
                return "large"

        elif effect_type == 'cliffs_delta':
            if abs_effect < 0.147:
                return "negligible"
            elif abs_effect < 0.33:
                return "small"
            elif abs_effect < 0.474:
                return "medium"
            else:
                return "large"

        else:
            return "unknown interpretation"

    @staticmethod
    def calculate_confidence_interval(effect_size: float, n1: int, n2: Optional[int] = None,
                                    effect_type: str = 'cohens_d', alpha: float = 0.05) -> tuple:
        """
        Calculate confidence interval for effect size.

        Parameters:
        -----------
        effect_size : float
            The effect size value
        n1, n2 : int
            Sample sizes
        effect_type : str
            Type of effect size
        alpha : float
            Significance level

        Returns:
        --------
        tuple : (lower_bound, upper_bound)
        """
        if effect_type == 'cohens_d' and n2 is not None:
            # Confidence interval for Cohen's d (independent samples)
            pooled_n = (n1 + n2) / (n1 * n2)
            se = np.sqrt(pooled_n + (effect_size**2) / (2 * (n1 + n2 - 2)))
            df = n1 + n2 - 2
            t_critical = stats.t.ppf(1 - alpha/2, df)
            margin = t_critical * se
            return (effect_size - margin, effect_size + margin)

        elif effect_type == 'r':
            # Confidence interval for correlation coefficient
            n = n1 if n2 is None else n1 + n2
            fisher_z = 0.5 * np.log((1 + effect_size) / (1 - effect_size))
            se_z = 1 / np.sqrt(n - 3)
            z_critical = stats.norm.ppf(1 - alpha/2)
            margin_z = z_critical * se_z

            lower_z = fisher_z - margin_z
            upper_z = fisher_z + margin_z

            lower_r = (np.exp(2 * lower_z) - 1) / (np.exp(2 * lower_z) + 1)
            upper_r = (np.exp(2 * upper_z) - 1) / (np.exp(2 * upper_z) + 1)

            return (lower_r, upper_r)

        else:
            warnings.warn(f"Confidence interval not implemented for {effect_type}")
            return (np.nan, np.nan)