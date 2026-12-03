# trig_slsne_cand_tns_ps1_north

The superluminous supernova Selector for AS5 / DUE TRIGGER (owner: Sebastian Gomez, UT Austin).

Each run writes the full list of SLSN candidates. A transient is selected if it passes the nominal strategy of the AS5 SLSN selection note:

- the most likely host within 1′ has a probability of chance coincidence **Pcc > 0.05** (no credible host), **or**
- the transient outshines that host by **Δm ≥ 1.5 mag**, where Δm = max(Δm_g, Δm_r) = host − brightest detection so far.

Merit is 1.0 if the transient has also been rising for 15 days or more (the under-guide tier) and 0.6 otherwise.

Transients come from the public TNS search and must have a ZTF light curve in ALeRCE with a detection in the last 20 days. Anything already classified on TNS is dropped; set `DROP_CLASSIFIED = False` to keep classified transients too.

The host galaxies come from the SDSS database (`sdss6db`). While `INCLUDE_GALAXIES = False` at the top of the Selector the database is not used, there is no Pcc or Δm cut, and every recent transient with photometry is selected.

## Files

| File | What it is |
|---|---|
| `trig_slsne_cand_tns_ps1_north.py` | The Selector. All settings are variables at the top. |
| `test_utah_setup.py` | Checks the folder, network, credentials and database on Utah. Writes no targets. |
| `sbatch_trig_slsne_cand_tns_ps1_north.sh` | Runs the Selector as a batch job and queues the next day's run. |
| `classification_catalog.dat` | FLEET's star/galaxy reference. Downloaded from the FLEET repository if missing. |

## Setting up on Utah

1. `cd /uufs/chpc.utah.edu/common/home/sdss10/sdss6work/due/selectors/u6079963`, then `git clone https://github.com/gmzsebastian/trig_slsne_cand_tns_ps1_north.git slsn-selector` and `cd slsn-selector`.
2. `module load uv/sdss`, then `./test_utah_setup.py`.
3. First run by hand with `MAX_OBJECTS = 200` in the Selector, then set it back to 0.
4. `sbatch sbatch_trig_slsne_cand_tns_ps1_north.sh`.

## Outputs

In `${DUE_ROOT}/selectors/u6079963/trig_slsne_cand_tns_ps1_north/<MJD>/`:

- `trig_slsne_cand_tns_ps1_north_<MJD>_targets.csv`: the target list in the TRIGGER output format.
- `trig_slsne_cand_tns_ps1_north_<MJD>_meta.yaml`: the run metadata, `mode: singular`.
- `trig_slsne_cand_tns_ps1_north_<MJD>_details.csv`: every transient examined, with its Pcc, host and peak magnitudes, Δm, rise time, and the reason it was or was not selected.
- `trig_slsne_cand_tns_ps1_north_<MJD>.log`

If more than 5% of the ALeRCE queries fail, or the database query fails, nothing is written, so the collector keeps the previous list instead of a truncated one.
