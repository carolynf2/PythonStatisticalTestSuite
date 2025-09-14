import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
from pathlib import Path

from ..core.data_structures import TestResult, AssumptionResult


class ReportGenerator:
    """Generate statistical reports in various formats."""

    def __init__(self, style: str = 'academic', decimal_places: int = 4):
        """
        Initialize report generator.

        Parameters:
        -----------
        style : str
            Report style: 'academic', 'business', 'technical'
        decimal_places : int
            Number of decimal places for numbers
        """
        self.style = style
        self.decimal_places = decimal_places

    def generate_report(self, results: List[TestResult],
                       format: str = 'html',
                       title: str = "Statistical Analysis Report",
                       include_assumptions: bool = True) -> str:
        """
        Generate comprehensive statistical report.

        Parameters:
        -----------
        results : List[TestResult]
            List of test results to include
        format : str
            Output format: 'html', 'text', 'json'
        title : str
            Report title
        include_assumptions : bool
            Whether to include assumption checking details

        Returns:
        --------
        str : Generated report content
        """
        if format == 'html':
            return self._generate_html_report(results, title, include_assumptions)
        elif format == 'text':
            return self._generate_text_report(results, title, include_assumptions)
        elif format == 'json':
            return self._generate_json_report(results, title, include_assumptions)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _generate_html_report(self, results: List[TestResult], title: str,
                            include_assumptions: bool) -> str:
        """Generate HTML report."""
        html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f8f9fa;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .report-meta {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .test-result {{
            background: white;
            margin: 20px 0;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .test-header {{
            background: #4a5568;
            color: white;
            padding: 15px 20px;
            font-size: 1.1em;
            font-weight: bold;
        }}
        .test-body {{
            padding: 20px;
        }}
        .result-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }}
        .result-item {{
            background: #f7fafc;
            padding: 15px;
            border-radius: 6px;
            border-left: 4px solid #667eea;
        }}
        .result-label {{
            font-weight: bold;
            color: #4a5568;
            font-size: 0.9em;
            margin-bottom: 5px;
        }}
        .result-value {{
            font-size: 1.1em;
            color: #2d3748;
        }}
        .interpretation {{
            background: #edf2f7;
            padding: 15px;
            border-radius: 6px;
            margin-top: 15px;
            border-left: 4px solid #48bb78;
        }}
        .assumptions {{
            margin-top: 20px;
        }}
        .assumption-item {{
            background: #f9f9f9;
            padding: 10px 15px;
            margin: 5px 0;
            border-radius: 4px;
            border-left: 3px solid #e2e8f0;
        }}
        .assumption-met {{
            border-left-color: #48bb78;
        }}
        .assumption-violated {{
            border-left-color: #f56565;
        }}
        .significant {{
            color: #e53e3e;
            font-weight: bold;
        }}
        .not-significant {{
            color: #4a5568;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #e2e8f0;
        }}
        th {{
            background: #f7fafc;
            font-weight: bold;
            color: #4a5568;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{title}</h1>
        <p>Statistical Analysis Report Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
    </div>

    <div class="report-meta">
        <h2>Report Summary</h2>
        <div class="result-grid">
            <div class="result-item">
                <div class="result-label">Total Tests Performed</div>
                <div class="result-value">{len(results)}</div>
            </div>
            <div class="result-item">
                <div class="result-label">Significant Results</div>
                <div class="result-value">{sum(1 for r in results if r.p_value < 0.05)}</div>
            </div>
            <div class="result-item">
                <div class="result-label">Assumptions Met</div>
                <div class="result-value">{sum(1 for r in results if r.assumptions_met)}/{len(results)}</div>
            </div>
        </div>
    </div>
"""

        # Add each test result
        for i, result in enumerate(results, 1):
            html_content += self._format_html_test_result(result, i, include_assumptions)

        html_content += """
    <div class="report-meta">
        <h2>Notes</h2>
        <p>This report was automatically generated by the Statistical Testing Automation Program.</p>
        <p>Please verify that all assumptions have been adequately checked before drawing conclusions.</p>
    </div>
</body>
</html>
"""
        return html_content

    def _format_html_test_result(self, result: TestResult, test_number: int,
                               include_assumptions: bool) -> str:
        """Format individual test result for HTML."""
        p_class = 'significant' if result.p_value < 0.05 else 'not-significant'

        html = f"""
    <div class="test-result">
        <div class="test-header">
            Test {test_number}: {result.test_name}
        </div>
        <div class="test-body">
            <div class="result-grid">
                <div class="result-item">
                    <div class="result-label">Test Statistic</div>
                    <div class="result-value">{self._format_number(result.statistic)}</div>
                </div>
                <div class="result-item">
                    <div class="result-label">P-value</div>
                    <div class="result-value {p_class}">{self._format_p_value(result.p_value)}</div>
                </div>
                <div class="result-item">
                    <div class="result-label">Degrees of Freedom</div>
                    <div class="result-value">{self._format_df(result.degrees_of_freedom)}</div>
                </div>
                <div class="result-item">
                    <div class="result-label">Sample Size</div>
                    <div class="result-value">{result.sample_size}</div>
                </div>
"""

        if result.effect_size is not None:
            html += f"""
                <div class="result-item">
                    <div class="result-label">{result.effect_size_name}</div>
                    <div class="result-value">{self._format_number(result.effect_size)}</div>
                </div>
"""

        if result.confidence_interval:
            html += f"""
                <div class="result-item">
                    <div class="result-label">95% Confidence Interval</div>
                    <div class="result-value">[{self._format_number(result.confidence_interval[0])}, {self._format_number(result.confidence_interval[1])}]</div>
                </div>
"""

        html += """
            </div>
            <div class="interpretation">
                <strong>Interpretation:</strong> """ + result.interpretation + """
            </div>
"""

        if include_assumptions and result.assumptions_details:
            html += """
            <div class="assumptions">
                <h4>Assumption Checking:</h4>
"""
            for assumption_name, assumption_result in result.assumptions_details.items():
                css_class = 'assumption-met' if assumption_result.assumption_met else 'assumption-violated'
                status = '✓' if assumption_result.assumption_met else '✗'
                html += f"""
                <div class="assumption-item {css_class}">
                    <strong>{status} {assumption_result.assumption_name}</strong>
                    ({assumption_result.test_used}: p = {self._format_p_value(assumption_result.p_value)})
                    <br><em>{assumption_result.recommendation}</em>
                </div>
"""

        html += """
            </div>
        </div>
    </div>
"""
        return html

    def _generate_text_report(self, results: List[TestResult], title: str,
                            include_assumptions: bool) -> str:
        """Generate plain text report."""
        report = f"""
{'=' * 80}
{title.center(80)}
{'=' * 80}
Generated on: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}

SUMMARY:
- Total tests performed: {len(results)}
- Significant results: {sum(1 for r in results if r.p_value < 0.05)}
- Tests with assumptions met: {sum(1 for r in results if r.assumptions_met)}/{len(results)}

{'=' * 80}
DETAILED RESULTS:
{'=' * 80}

"""

        for i, result in enumerate(results, 1):
            report += self._format_text_test_result(result, i, include_assumptions)
            report += '\n' + '-' * 80 + '\n\n'

        report += """
NOTES:
- This report was automatically generated.
- Please verify assumption compliance before drawing conclusions.
- Effect sizes should be interpreted in the context of the research domain.
"""

        return report

    def _format_text_test_result(self, result: TestResult, test_number: int,
                               include_assumptions: bool) -> str:
        """Format individual test result for text."""
        text = f"""
Test {test_number}: {result.test_name}
{'-' * (len(f'Test {test_number}: {result.test_name}'))}

Test Statistic: {self._format_number(result.statistic)}
P-value: {self._format_p_value(result.p_value)} {'***' if result.p_value < 0.001 else '**' if result.p_value < 0.01 else '*' if result.p_value < 0.05 else 'ns'}
Degrees of Freedom: {self._format_df(result.degrees_of_freedom)}
Sample Size: {result.sample_size}
"""

        if result.effect_size is not None:
            text += f"{result.effect_size_name}: {self._format_number(result.effect_size)}\n"

        if result.confidence_interval:
            text += f"95% CI: [{self._format_number(result.confidence_interval[0])}, {self._format_number(result.confidence_interval[1])}]\n"

        text += f"\nInterpretation: {result.interpretation}\n"

        if include_assumptions and result.assumptions_details:
            text += "\nAssumption Checking:\n"
            for assumption_name, assumption_result in result.assumptions_details.items():
                status = 'MET' if assumption_result.assumption_met else 'VIOLATED'
                text += f"  {assumption_result.assumption_name}: {status} (p = {self._format_p_value(assumption_result.p_value)})\n"
                text += f"    {assumption_result.recommendation}\n"

        return text

    def _generate_json_report(self, results: List[TestResult], title: str,
                            include_assumptions: bool) -> str:
        """Generate JSON report."""
        report_data = {
            'title': title,
            'generated_at': datetime.now().isoformat(),
            'summary': {
                'total_tests': len(results),
                'significant_results': sum(1 for r in results if r.p_value < 0.05),
                'assumptions_met': sum(1 for r in results if r.assumptions_met)
            },
            'results': []
        }

        for result in results:
            result_dict = {
                'test_name': result.test_name,
                'statistic': result.statistic,
                'p_value': result.p_value,
                'degrees_of_freedom': result.degrees_of_freedom,
                'effect_size': result.effect_size,
                'effect_size_name': result.effect_size_name,
                'confidence_interval': result.confidence_interval,
                'interpretation': result.interpretation,
                'assumptions_met': result.assumptions_met,
                'sample_size': result.sample_size,
                'power': result.power
            }

            if include_assumptions and result.assumptions_details:
                result_dict['assumptions'] = {}
                for name, assumption in result.assumptions_details.items():
                    result_dict['assumptions'][name] = {
                        'assumption_name': assumption.assumption_name,
                        'test_used': assumption.test_used,
                        'statistic': assumption.statistic,
                        'p_value': assumption.p_value,
                        'assumption_met': assumption.assumption_met,
                        'violation_severity': assumption.violation_severity,
                        'recommendation': assumption.recommendation
                    }

            report_data['results'].append(result_dict)

        return json.dumps(report_data, indent=2, default=str)

    def save_report(self, content: str, filename: str, format: str = 'html'):
        """
        Save report to file.

        Parameters:
        -----------
        content : str
            Report content
        filename : str
            Output filename
        format : str
            File format
        """
        file_path = Path(filename)

        # Add extension if not present
        if not file_path.suffix:
            file_path = file_path.with_suffix(f'.{format}')

        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"Report saved to: {file_path.absolute()}")

    def _format_number(self, value: float) -> str:
        """Format number according to decimal places setting."""
        if pd.isna(value):
            return 'N/A'
        return f"{value:.{self.decimal_places}f}"

    def _format_p_value(self, p_value: float) -> str:
        """Format p-value with appropriate precision."""
        if pd.isna(p_value):
            return 'N/A'
        if p_value < 0.001:
            return "< 0.001"
        else:
            return f"{p_value:.3f}"

    def _format_df(self, df) -> str:
        """Format degrees of freedom."""
        if df is None:
            return 'N/A'
        if isinstance(df, tuple):
            return f"({df[0]}, {df[1]})"
        else:
            return str(int(df))

    def create_summary_table(self, results: List[TestResult]) -> pd.DataFrame:
        """
        Create summary table of results.

        Parameters:
        -----------
        results : List[TestResult]
            Test results to summarize

        Returns:
        --------
        pd.DataFrame : Summary table
        """
        summary_data = []

        for result in results:
            summary_data.append({
                'Test': result.test_name,
                'Statistic': result.statistic,
                'P-value': result.p_value,
                'Effect Size': result.effect_size,
                'Effect Size Type': result.effect_size_name,
                'Sample Size': result.sample_size,
                'Assumptions Met': result.assumptions_met,
                'Significant': result.p_value < 0.05
            })

        return pd.DataFrame(summary_data)