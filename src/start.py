"""Choose the flight repository before loading any of its Python modules."""

import argparse
import os
import sys
from pathlib import Path
from tello_paths import ROOT, RUNS, validate_repo, pick_repo, saved_repo, save_repo


def start():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--repo")
    group.add_argument("--choose-repo", action="store_true")
    options, rest = parser.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print(
            "--repo PATH      Select and remember a drone-swarm-research checkout\n"
            "--choose-repo    Open the repository picker again"
        )
        if not saved_repo() and not options.repo:
            print(
                "Run without arguments to set up the simulator. See README.md for flight controls."
            )
            return
    try:
        if options.repo:
            repo = validate_repo(
                Path(os.environ.get("TELLO_LAUNCH_CWD", os.getcwd()))
                / Path(options.repo).expanduser()
            )
            save_repo(repo)
        else:
            repo = None if options.choose_repo else saved_repo()
            if repo is None:
                if "--headless" in rest:
                    parser.error(
                        "First run requires --repo PATH or a graphical launch."
                    )
                repo = pick_repo()
                save_repo(repo)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    os.environ["TELLO_REPO"] = str(repo)
    RUNS.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    sys.argv[1:] = rest
    from tello_sim import main

    main()


if __name__ == "__main__":
    start()
