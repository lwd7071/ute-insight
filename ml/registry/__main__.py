"""Build the local Validation experiment registry."""
from .registry import ModelRegistry


def main():
    registry = ModelRegistry()
    path = registry.publish()
    index = registry.index()
    print(f"Registry: {index['run_count']} runs, {index['selected_count']}/36 provisional pairs, {len(index['issues'])} issues; Test locked")
    print(path)


if __name__ == "__main__":
    main()
