#!/bin/bash
#SBATCH --job-name=trig_slsne_cand_tns_ps1_north
#SBATCH --clusters=granite
#SBATCH --account=sdss
#SBATCH --partition=granite
#SBATCH --qos=granite-freecycle
#SBATCH --time=01:00:00
#SBATCH --mem=4G
#SBATCH --output=slurm_trig_slsne_cand_tns_ps1_north_%j.out

# Runs the SLSN Selector once, as a batch job on granite. Submit it from the
# folder that holds trig_slsne_cand_tns_ps1_north.py:
#
#     sbatch sbatch_trig_slsne_cand_tns_ps1_north.sh
#
# The time and memory above are generous first guesses. After the first job,
#     sacct -M granite -j <jobid> --format=JobID,Elapsed,MaxRSS,State
# gives the real numbers, which is what Joel asked every Selector owner for.

# Time of day (Utah time) at which the job submits itself again for the next day. Leave
# empty to run once only (for example if it is started by cron or scrontab)
RESUBMIT_AT="11:00"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Queue tomorrow's run first, so that a failure today does not break the chain
if [ -n "${RESUBMIT_AT}" ]; then
    sbatch --begin="${RESUBMIT_AT}" sbatch_trig_slsne_cand_tns_ps1_north.sh
fi

module load uv/sdss
./trig_slsne_cand_tns_ps1_north.py
