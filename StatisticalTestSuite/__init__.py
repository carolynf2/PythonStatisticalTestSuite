"""
Statistical Testing Automation Program

A comprehensive Python package for automated statistical testing with assumption checking,
effect size calculations, and professional report generation.
"""

from .core import StatisticalTestSuite, TestResult, AssumptionResult
from .reporting import ReportGenerator
from .interfaces import StatisticalTestCLI

__version__ = "1.0.0"
__author__ = "Statistical Testing Automation Program"

__all__ = [
    'StatisticalTestSuite',
    'TestResult',
    'AssumptionResult',
    'ReportGenerator',
    'StatisticalTestCLI'
]