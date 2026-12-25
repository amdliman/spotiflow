"""Round 3: E4, E5 and E6 trained on A8 labels, and the frozen FCU-Net benchmark under one evaluation.

Configuration: ``configs/round3.yaml``. Command line: ``python -m bragg_spotiflow.round3 ACTION``, wrapped by
``slurm/launch_round3.sh``. Outputs go to ``<runs>/sf-bragg-round3``; the v2, Round 2 and A8 runs are only read.
"""
