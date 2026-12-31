"""Command-line entry point."""
import argparse

from survey_agent import Config, run_survey


def main():
    defaults = Config()
    parser = argparse.ArgumentParser(description="Write a draft survey from arXiv papers.")
    parser.add_argument("topic", help="research topic to survey")
    parser.add_argument("-o", "--output", default="survey.md", help="output Markdown file")
    parser.add_argument("--db", default=defaults.db_path, help="SQLite database path")
    parser.add_argument("--model", default=defaults.model, help="OpenRouter model id")
    parser.add_argument("--max-papers", type=int, default=defaults.max_papers,
                        choices=range(1, 11), metavar="1-10")
    parser.add_argument("--reuse-db", action="store_true",
                        help="reuse papers already in the database (otherwise it is rebuilt)")
    args = parser.parse_args()

    config = Config(model=args.model, db_path=args.db, max_papers=args.max_papers)
    run_survey(args.topic, config, args.output, args.reuse_db)


if __name__ == "__main__":
    main()
