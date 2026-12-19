"""Entry point: run the compiled agent on an image, with LangSmith tracing."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Animal Explorer agent")
    parser.add_argument("image", help="Path to an animal image")
    args = parser.parse_args()
    raise NotImplementedError(f"Agent not implemented yet ({args.image})")


if __name__ == "__main__":
    main()
