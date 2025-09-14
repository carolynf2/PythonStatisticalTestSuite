import argparse
import pandas as pd
import sys
from pathlib import Path
from typing import Optional, List

from ..core import StatisticalTestSuite
from ..reporting import ReportGenerator


class StatisticalTestCLI:
    """Command-line interface for statistical testing suite."""

    def __init__(self):
        self.test_suite = None
        self.report_generator = None

    def run(self):
        """Main CLI entry point."""
        parser = self._create_parser()
        args = parser.parse_args()

        # Initialize test suite with user parameters
        self.test_suite = StatisticalTestSuite(
            alpha=args.alpha,
            missing_strategy=args.missing_strategy,
            outlier_method=args.outlier_method
        )

        self.report_generator = ReportGenerator(
            style=args.report_style,
            decimal_places=args.decimal_places
        )

        try:
            if args.command == 'test':
                self._run_test_command(args)
            elif args.command == 'assumptions':
                self._run_assumptions_command(args)
            elif args.command == 'report':
                self._run_report_command(args)
            elif args.command == 'recommend':
                self._run_recommend_command(args)
            else:
                parser.print_help()

        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    def _create_parser(self):
        """Create command-line argument parser."""
        parser = argparse.ArgumentParser(
            description="Statistical Testing Automation Program",
            prog="stattest"
        )

        # Global options
        parser.add_argument("--alpha", type=float, default=0.05,
                          help="Significance level (default: 0.05)")
        parser.add_argument("--missing-strategy", choices=['ignore', 'warn', 'error'],
                          default='warn', help="How to handle missing data")
        parser.add_argument("--outlier-method", choices=['iqr', 'zscore', 'modified_zscore'],
                          default='iqr', help="Outlier detection method")
        parser.add_argument("--report-style", choices=['academic', 'business', 'technical'],
                          default='academic', help="Report style")
        parser.add_argument("--decimal-places", type=int, default=4,
                          help="Number of decimal places in output")

        # Subcommands
        subparsers = parser.add_subparsers(dest='command', help='Available commands')

        # Test command
        test_parser = subparsers.add_parser('test', help='Run statistical tests')
        test_parser.add_argument('data_file', help='Input data file (CSV, Excel, etc.)')
        test_parser.add_argument('target_column', help='Target/dependent variable column')
        test_parser.add_argument('--group-columns', nargs='+',
                               help='Grouping variable columns')
        test_parser.add_argument('--test-type', choices=['auto', 'one_sample_t', 'independent_t', 'paired_t'],
                               default='auto', help='Specific test type')
        test_parser.add_argument('--alternative', choices=['two-sided', 'greater', 'less'],
                               default='two-sided', help='Alternative hypothesis')
        test_parser.add_argument('--population-mean', type=float,
                               help='Population mean for one-sample t-test')
        test_parser.add_argument('--output', help='Output report file')
        test_parser.add_argument('--format', choices=['html', 'text', 'json'],
                               default='text', help='Output format')

        # Assumptions command
        assumptions_parser = subparsers.add_parser('assumptions',
                                                 help='Check statistical assumptions')
        assumptions_parser.add_argument('data_file', help='Input data file')
        assumptions_parser.add_argument('target_column', help='Target variable column')
        assumptions_parser.add_argument('test_type', help='Test type for assumption checking')
        assumptions_parser.add_argument('--group-columns', nargs='+',
                                      help='Grouping variable columns')

        # Report command
        report_parser = subparsers.add_parser('report', help='Generate report from results')
        report_parser.add_argument('results_file', help='JSON results file')
        report_parser.add_argument('--output', help='Output report file')
        report_parser.add_argument('--format', choices=['html', 'text', 'json'],
                                 default='html', help='Output format')
        report_parser.add_argument('--title', default='Statistical Analysis Report',
                                 help='Report title')

        # Recommend command
        recommend_parser = subparsers.add_parser('recommend',
                                               help='Get test recommendations')
        recommend_parser.add_argument('data_file', help='Input data file')
        recommend_parser.add_argument('target_column', help='Target variable column')
        recommend_parser.add_argument('--group-columns', nargs='+',
                                    help='Grouping variable columns')

        return parser

    def _load_data(self, file_path: str) -> pd.DataFrame:
        """Load data from file."""
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        if file_path.suffix.lower() == '.csv':
            return pd.read_csv(file_path)
        elif file_path.suffix.lower() in ['.xlsx', '.xls']:
            return pd.read_excel(file_path)
        elif file_path.suffix.lower() == '.json':
            return pd.read_json(file_path)
        elif file_path.suffix.lower() == '.parquet':
            return pd.read_parquet(file_path)
        else:
            # Try CSV as default
            try:
                return pd.read_csv(file_path)
            except Exception:
                raise ValueError(f"Unsupported file format: {file_path.suffix}")

    def _run_test_command(self, args):
        """Run statistical test command."""
        print(f"Loading data from {args.data_file}...")
        data = self._load_data(args.data_file)

        print(f"Data loaded: {len(data)} rows, {len(data.columns)} columns")

        # Validate columns
        if args.target_column not in data.columns:
            raise ValueError(f"Target column '{args.target_column}' not found in data")

        if args.group_columns:
            missing_cols = [col for col in args.group_columns if col not in data.columns]
            if missing_cols:
                raise ValueError(f"Group columns not found: {missing_cols}")

        # Run appropriate test
        result = None

        if args.test_type == 'one_sample_t' or (args.test_type == 'auto' and not args.group_columns):
            if args.population_mean is None:
                # Use sample mean as default comparison
                args.population_mean = data[args.target_column].mean()
                print(f"Using sample mean ({args.population_mean:.4f}) as comparison value")

            result = self.test_suite.t_test_one_sample(
                data[args.target_column], args.population_mean, args.alternative
            )

        elif args.test_type in ['independent_t', 'auto'] and args.group_columns:
            if len(args.group_columns) == 1:
                result = self.test_suite.t_test_independent_from_dataframe(
                    data, args.target_column, args.group_columns[0],
                    alternative=args.alternative
                )
            else:
                raise NotImplementedError("Multi-factor ANOVA not yet implemented")

        elif args.test_type == 'paired_t':
            if len(args.group_columns) != 1:
                raise ValueError("Paired t-test requires exactly one grouping variable")

            # Assume paired data is in long format with two groups
            groups = data[args.group_columns[0]].unique()
            if len(groups) != 2:
                raise ValueError(f"Expected 2 groups for paired t-test, found {len(groups)}")

            group1_data = data[data[args.group_columns[0]] == groups[0]][args.target_column]
            group2_data = data[data[args.group_columns[0]] == groups[1]][args.target_column]

            result = self.test_suite.t_test_paired(group1_data, group2_data, args.alternative)

        if result is None:
            raise ValueError("Could not determine appropriate test for given parameters")

        # Display results
        self._display_test_result(result, args.format)

        # Save to file if requested
        if args.output:
            if args.format == 'json':
                # Save raw result as JSON
                import json
                result_dict = self._test_result_to_dict(result)
                with open(args.output, 'w') as f:
                    json.dump(result_dict, f, indent=2, default=str)
            else:
                # Generate formatted report
                report_content = self.report_generator.generate_report(
                    [result], args.format, include_assumptions=True
                )
                self.report_generator.save_report(report_content, args.output, args.format)

            print(f"Results saved to: {args.output}")

    def _run_assumptions_command(self, args):
        """Run assumption checking command."""
        print(f"Loading data from {args.data_file}...")
        data = self._load_data(args.data_file)

        target_data = data[args.target_column]

        if args.group_columns:
            group_data = data[args.group_columns[0]] if len(args.group_columns) == 1 else None
            assumptions = self.test_suite.check_assumptions(target_data, args.test_type, group_data)
        else:
            assumptions = self.test_suite.check_assumptions(target_data, args.test_type)

        self._display_assumptions(assumptions)

    def _run_report_command(self, args):
        """Generate report from results file."""
        # This would load results from JSON and generate a formatted report
        # Implementation depends on how results are stored
        print("Report generation from file not yet implemented")

    def _run_recommend_command(self, args):
        """Get test recommendations."""
        print(f"Loading data from {args.data_file}...")
        data = self._load_data(args.data_file)

        recommendations = self.test_suite.get_test_recommendations(
            data, args.target_column, args.group_columns
        )

        self._display_recommendations(recommendations)

    def _display_test_result(self, result, format_type):
        """Display test result in specified format."""
        if format_type == 'json':
            import json
            result_dict = self._test_result_to_dict(result)
            print(json.dumps(result_dict, indent=2, default=str))

        elif format_type == 'text':
            print("\n" + "="*60)
            print(f"TEST RESULT: {result.test_name}")
            print("="*60)
            print(f"Test Statistic: {result.statistic:.4f}")
            print(f"P-value: {result.p_value:.4f} {'***' if result.p_value < 0.001 else '**' if result.p_value < 0.01 else '*' if result.p_value < 0.05 else 'ns'}")
            print(f"Degrees of Freedom: {result.degrees_of_freedom}")
            print(f"Sample Size: {result.sample_size}")

            if result.effect_size is not None:
                print(f"{result.effect_size_name}: {result.effect_size:.4f}")

            if result.confidence_interval:
                print(f"95% CI: [{result.confidence_interval[0]:.4f}, {result.confidence_interval[1]:.4f}]")

            print(f"\nInterpretation: {result.interpretation}")

            print(f"\nAssumptions Met: {'Yes' if result.assumptions_met else 'No'}")

            if result.assumptions_details:
                print("\nAssumption Details:")
                for name, assumption in result.assumptions_details.items():
                    status = "✓" if assumption.assumption_met else "✗"
                    print(f"  {status} {assumption.assumption_name} (p = {assumption.p_value:.3f})")
                    if not assumption.assumption_met:
                        print(f"      Recommendation: {assumption.recommendation}")

        elif format_type == 'html':
            report_content = self.report_generator.generate_report(
                [result], 'html', include_assumptions=True
            )
            print(report_content)

    def _display_assumptions(self, assumptions):
        """Display assumption checking results."""
        print("\n" + "="*60)
        print("ASSUMPTION CHECK RESULTS")
        print("="*60)

        for name, assumption in assumptions.items():
            status = "✓ PASSED" if assumption.assumption_met else "✗ FAILED"
            severity = f" ({assumption.violation_severity})" if not assumption.assumption_met else ""

            print(f"\n{assumption.assumption_name}: {status}{severity}")
            print(f"  Test: {assumption.test_used}")
            print(f"  Statistic: {assumption.statistic:.4f}")
            print(f"  P-value: {assumption.p_value:.4f}")
            print(f"  Recommendation: {assumption.recommendation}")

    def _display_recommendations(self, recommendations):
        """Display test recommendations."""
        print("\n" + "="*60)
        print("TEST RECOMMENDATIONS")
        print("="*60)

        summary = recommendations['data_summary']
        print(f"\nData Summary:")
        print(f"  Observations: {summary.n_observations}")
        print(f"  Missing values: {summary.missing_values}")
        print(f"  Outliers detected: {summary.outliers_detected}")

        if summary.n_groups:
            print(f"  Number of groups: {summary.n_groups}")

        print(f"\nRecommended Tests:")
        for test in recommendations['recommended_tests']:
            print(f"  • {test}")

        print(f"\nAlternative Tests:")
        for test in recommendations['alternative_tests']:
            print(f"  • {test}")

        print(f"\nAssumptions to Check:")
        for assumption in recommendations['assumptions_to_check']:
            print(f"  • {assumption}")

    def _test_result_to_dict(self, result):
        """Convert TestResult to dictionary for JSON serialization."""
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

        if result.assumptions_details:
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

        return result_dict


def main():
    """Entry point for CLI."""
    cli = StatisticalTestCLI()
    cli.run()


if __name__ == '__main__':
    main()