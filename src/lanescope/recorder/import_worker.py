import os
import pickle
import sys

from lanescope.recorder import capture


def main() -> None:
    """Save the traces of a batch of launches and write their results for the import."""
    given, taken = sys.argv[1:3]
    with open(given, "rb") as file:
        out_dir, launches, modules = pickle.load(file)
    saved = [capture.save_trace(out_dir, launch, modules) for launch in launches]
    staged = f"{taken}.part"
    with open(staged, "wb") as file:
        pickle.dump(saved, file)
    os.replace(staged, taken)


if __name__ == "__main__":
    main()
