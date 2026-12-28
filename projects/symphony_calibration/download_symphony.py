"""
Download the Symphony Milky-Way suite halo catalogues (about 0.8 GB) with
symlib. Get a username and password from the Symphony data-access form
(https://web.stanford.edu/group/gfc/gfcsims/build/html/data_access.html),
then:

    pip install -U symlib
    export SYMPHONY_USER=... SYMPHONY_PASSWORD=...
    export SYMPHONY_DATA_DIR=/path/to/scratch/symphony
    python download_symphony.py

The credentials are read from the environment so they never end up in a
file in the repository.
"""

import os

import symlib

from common import load_params

params = load_params()
user, password = os.environ["SYMPHONY_USER"], os.environ["SYMPHONY_PASSWORD"]
os.makedirs(params["symphony_data_dir"], exist_ok=True)
symlib.download_files(user, password, params["suite"], None, params["symphony_data_dir"], target="halos")
print(f"downloaded {params['suite']} halos to {params['symphony_data_dir']}")
