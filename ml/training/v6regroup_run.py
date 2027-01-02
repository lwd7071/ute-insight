"""Read the fixed previous configuration, never select by Validation."""

from ml.training.v6os36_roster import read, verify_split
from ml.training.v6regroup_split import D, verify_inputs


def selected():
    verify_split()
    selection = read(D / "selection.json")
    verify_inputs(selection["inputs"])
    verify_inputs(selection["hashes"])
    return selection["outer"]["-1"]
