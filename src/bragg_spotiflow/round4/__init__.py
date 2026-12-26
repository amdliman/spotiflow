"""Round 4: does acquisition information (angle, probe, encoder, auxiliary supervision) improve center detection?

Brief: ``prompts/Spotiflow_Round_4_Agent_Prompt.md``. Settings: ``configs/round4.yaml``. Run:
``slurm/launch_round4.sh``. The PI capped the run at 4 GPU-hours:
every arm is screened for 2 epochs, only the winner and M0 go on to 4 epochs and to the test split.
"""
