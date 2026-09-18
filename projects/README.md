# projects/

Real production runs -- science-grade tree ensembles for a specific
project, as opposed to `notebooks/tutorials/` (a walkthrough for a new
user) or `validation/` (dev-time checks against SatGen/the literature,
gitignored).

Each subdirectory here is self-contained:

    projects/<name>/
        params.yaml    # every run parameter, explicit and documented
        run.py          # `python projects/<name>/run.py` (see its own
                         # README for server/array-job usage)
        README.md       # design notes specific to this project

Outputs are NOT written here -- they go to
`local_data/projects/<name>/...` (gitignored, like the rest of
`local_data/`), since a multi-thousand-tree ensemble has no business
living in git.

Current projects:

- `symphony_mw/`      -- 100 resamplings each of the 45 Symphony
                          Milky-Way-suite hosts (4500 trees total).
- `cluster_lensing/`  -- 3 cluster-mass (1e15 Msun/h) systems at
                          z=0.2/0.4/0.6 (3 trees total), each flagged
                          for artificial disruption (Green, van den
                          Bosch & Jiang 2021) as a post-processing pass
                          -- see its README.
