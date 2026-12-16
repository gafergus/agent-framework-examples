from __future__ import annotations

import argparse
import json
import sys

from dotenv import find_dotenv, load_dotenv

from .census import CensusAPIError, CensusToolkit
from .compare import FRAMEWORKS, load_latest, report, run_comparison
from .llm import LLM

DESCRIPTIONS = {
    "react": "ReAct: one agent in a Thought -> Action -> Observation loop",
    "mrkl": "MRKL: an LLM router sends the task through expert modules",
    "cot": "Chain-of-thought: plan up front, reason before each step",
    "multi": "Multi-agent: an orchestrator delegates to four specialist agents (tool use)",
    "react-team": "Multi-agent ReAct team, hand-written: a ReAct supervisor over ReAct workers",
    "react-team-langgraph": "Multi-agent ReAct team on LangGraph: the same team as a state graph",
}


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command line parser with one subcommand per framework plus compare.

    :return: The argument parser
    """
    parser = argparse.ArgumentParser(
        prog="map-agents",
        description="Build a US population density map with different agent architectures.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def common(subparser: argparse.ArgumentParser) -> None:
        """
        Add the options shared by every subcommand.

        :param subparser: Subcommand parser to add the options to
        """
        subparser.add_argument("--output-dir", default="outputs", help="where maps are saved")
        subparser.add_argument("--log-dir", default="logs", help="where reasoning traces are saved")
        subparser.add_argument(
            "--model", default=None, help="model ID (default: $ANTHROPIC_MODEL or claude-opus-5-5)"
        )
        subparser.add_argument(
            "--quiet", action="store_true", help="do not print each reasoning step"
        )

    for key, help_text in DESCRIPTIONS.items():
        subparser = subparsers.add_parser(key, help=help_text, description=help_text)
        subparser.add_argument("--task", default=None, help="override the default task text")
        common(subparser)

    subparser = subparsers.add_parser("compare", help="run several frameworks and compare them")
    subparser.add_argument("--only", nargs="+", choices=list(FRAMEWORKS), help="frameworks to run")
    subparser.add_argument("--results-dir", default="agent_results")
    subparser.add_argument(
        "--analysis-only",
        action="store_true",
        help="print the latest saved comparison without calling any API",
    )
    common(subparser)
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Run one framework, or a comparison, from the command line.

    :param argv: Command line arguments, defaults to sys.argv
    :return: Exit code, 0 on success
    """
    load_dotenv(find_dotenv(usecwd=True))  # .env in or above the working directory
    args = build_parser().parse_args(argv)
    toolkit = CensusToolkit(output_dir=args.output_dir)

    try:
        if args.command == "compare":
            if args.analysis_only:
                folder, records = load_latest(args.results_dir)
            else:
                folder = run_comparison(
                    args.only,
                    results_dir=args.results_dir,
                    toolkit=toolkit,
                    log_dir=args.log_dir,
                    echo=not args.quiet,
                    model=args.model,
                )
                records = json.loads((folder / "metrics.json").read_text())
            print("\n" + report(records))
            print(f"\nResults, charts and map comparison: {folder}")
            return 0 if all(record.get("success") for record in records) else 1

        llm = LLM(model=args.model)
        agent = FRAMEWORKS[args.command](
            llm=llm, toolkit=toolkit, log_dir=args.log_dir, echo=not args.quiet
        )
        result = agent.run(args.task) if args.task else agent.run()
    except (CensusAPIError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if type(exc).__module__.startswith("anthropic") or "authentication" in str(exc).lower():
            print(
                f"Anthropic API error: {exc}\nSet ANTHROPIC_API_KEY in .env (see .env.example) "
                "or run `ant auth login`.",
                file=sys.stderr,
            )
            return 2
        raise

    print(f"\n{'=' * 70}\n{result.framework}: {'success' if result.success else 'FAILED'}")
    print(f"Steps: {' -> '.join(result.steps)}")
    if result.output_path:
        print(f"Map: {result.output_path}")
    if result.trace and result.trace.path:
        print(f"Trace: {result.trace.path}")
    print(f"LLM usage: {llm.usage.as_dict()}")
    if result.summary:
        print(f"\n{result.summary}")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
