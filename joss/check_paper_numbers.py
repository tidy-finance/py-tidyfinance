"""Check that the dataset count in joss/paper.md matches the package.

The paper says "N datasets from M providers". N is the number of rows of
list_supported_datasets(), and M the number of its domains, both without
"Pseudo Data", which is simulated. Exits with status 1 if the paper
differs from the package.
"""

import re
import sys
from pathlib import Path

import tidyfinance as tf

paper = (Path(__file__).parent / "paper.md").read_text(encoding="utf-8")
match = re.search(r"([\d,]+) datasets from (\d+) providers", paper)
if match is None:
    sys.exit("paper.md has no sentence '... datasets from ... providers'.")
paper_datasets = int(match.group(1).replace(",", ""))
paper_providers = int(match.group(2))

domains = [
    domain
    for domain in tf.list_supported_datasets()["domain"]
    if domain != "Pseudo Data"
]
n_datasets = len(domains)
n_providers = len(set(domains))

print(
    f"Paper: {paper_datasets} datasets from {paper_providers} providers. "
    f"Package: {n_datasets} datasets from {n_providers} providers."
)
if (paper_datasets, paper_providers) != (n_datasets, n_providers):
    sys.exit("Update the dataset count in paper.md.")
