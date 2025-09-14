from dataclasses import dataclass
from typing import Dict, List, Optional, Union, Any
import pandas as pd


@dataclass
class TestResult:
    """Core data structure for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    degrees_of_freedom: Optional[Union[int, tuple]]
    effect_size: Optional[float]
    effect_size_name: str
    confidence_interval: Optional[tuple]
    interpretation: str
    assumptions_met: bool
    assumptions_details: Dict[str, 'AssumptionResult']
    sample_size: int
    power: Optional[float]

    def __post_init__(self):
        """Validate the test result data after initialization."""
        if self.p_value < 0 or self.p_value > 1:
            raise ValueError("p_value must be between 0 and 1")
        if self.sample_size <= 0:
            raise ValueError("sample_size must be positive")


@dataclass
class AssumptionResult:
    """Results from statistical assumption testing."""
    assumption_name: str
    test_used: str
    statistic: float
    p_value: float
    assumption_met: bool
    violation_severity: str  # 'none', 'mild', 'moderate', 'severe'
    recommendation: str

    def __post_init__(self):
        """Validate assumption result data."""
        valid_severities = ['none', 'mild', 'moderate', 'severe']
        if self.violation_severity not in valid_severities:
            raise ValueError(f"violation_severity must be one of {valid_severities}")
        if self.p_value < 0 or self.p_value > 1:
            raise ValueError("p_value must be between 0 and 1")


@dataclass
class PowerAnalysisResult:
    """Results from statistical power analysis."""
    effect_size: float
    sample_size: int
    alpha: float
    power: float
    analysis_type: str  # 'achieved_power', 'required_n', 'detectable_effect'


@dataclass
class MultipleComparisonResult:
    """Results from multiple comparison correction."""
    original_p_values: List[float]
    corrected_p_values: List[float]
    correction_method: str
    rejected_hypotheses: List[bool]
    alpha: float


@dataclass
class DataSummary:
    """Summary statistics for input data."""
    n_observations: int
    n_groups: Optional[int]
    missing_values: int
    data_types: Dict[str, str]
    outliers_detected: int
    summary_stats: Dict[str, Any]