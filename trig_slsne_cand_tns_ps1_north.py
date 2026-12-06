#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy",
#     "pandas",
#     "requests",
#     "pyyaml",
#     "alerce",
#     "psycopg[binary]",
#     "dustmaps",
#     "astropy",
# ]
# ///
"""
trig_slsne_cand_tns_ps1_north: the SLSN Selector for AS5 / DUE TRIGGER.

Each run writes the complete list of SLSN candidates worth a fiber right now
(a "singular" Selector), in the format of the "TRIGGER Selectors output
format" wiki page:

    <OUTPUT_BASE>/<MJD>/trig_slsne_cand_tns_ps1_north_<MJD>_targets.csv
    <OUTPUT_BASE>/<MJD>/trig_slsne_cand_tns_ps1_north_<MJD>_meta.yaml
    <OUTPUT_BASE>/<MJD>/trig_slsne_cand_tns_ps1_north_<MJD>_details.csv   every object looked at, and why it was or was not selected
    <OUTPUT_BASE>/<MJD>/trig_slsne_cand_tns_ps1_north_<MJD>.log

What a run does:

    1. Asks the public TNS search for the transients discovered in the last
       DISCOVERY_WINDOW_DAYS (no API key, the way Ben Rose's Selector does)
       and keeps the ones north of DEC_MIN that have no classification (see
       DROP_CLASSIFIED)
    2. Finds the ZTF object at each position in ALeRCE (3 arcsec cone) and
       downloads its light curve, alerts plus forced photometry
    3. Queries sdss6db for every PS1 stack and SDSS source within 1 arcmin
       (only if INCLUDE_GALAXIES is True; while it is False steps 3-5 are
       skipped and every transient with recent photometry is selected)
    4. Finds the most likely host the way FLEET does: the catalog source with
       the lowest probability of chance coincidence, Pcc
    5. Triggers on the nominal strategy of the AS5 SLSN selection note:

           Pcc > PCC_THRESHOLD   (no credible host)
           or  Dm >= DM_THRESHOLD, where Dm = max(Dm_g, Dm_r) = host - peak

       Peak is the brightest detection so far, so a transient triggers as
       soon as it passes
    6. Sets merit: MERIT_UNDERGUIDE if the transient has also been rising for
       RISE_THRESHOLD days, MERIT_NOMINAL otherwise, MERIT_FALLBACK for
       transients without a ZTF light curve (see USE_TNS_FALLBACK)

TNS and ALeRCE both refuse a client that asks too much too fast, so the TNS
list and the ALeRCE answers are kept in CACHE_DIR between runs. A normal run
asks TNS only for the last few days and asks ALeRCE only about the transients
whose answer can have changed (see TNS_RECENT_DAYS and OK_ACTIVE_DAYS). The
first run, with no cache, asks about everything and may take a few runs to
get through it all (see ALERCE_TIME_BUDGET).

The host association is a port of fleet/catalog.py (catalog_operations and
get_best_host) limited to the columns that exist in sdss6db. It was checked
against the FLEET results the cuts were chosen on with validate_selector.py.

Nothing is passed on the command line. Edit the settings below and run:

    ./trig_slsne_cand_tns_ps1_north.py          (on Utah, after module load uv/sdss)
    python trig_slsne_cand_tns_ps1_north.py     (anywhere the packages above are installed)

Credentials are never written in this file:
    TNS      none needed, the public search has no key
    sdss6db  only needed if INCLUDE_GALAXIES is True.
             ~/.pgpass, one line:  operations.sdss.org:*:sdss6db:sdss_user:<password>
             (chmod 600 ~/.pgpass)
"""

import datetime
import io
import math
import os
import pathlib
import pickle
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# --- Host galaxies ---------------------------------------------------------
# False until sdss_user can read the trigger schema in sdss6db. While False
# the database is never queried, there is no Pcc or Dm, every transient with
# photometry that was detected recently is selected, and merit comes from
# the rise time alone. Set to True once the database access works
INCLUDE_GALAXIES = True

# --- Who and where ---------------------------------------------------------
SELECTOR = 'trig_slsne_cand_tns_ps1_north'
CHPC_USERNAME = 'u6079963'
REPO_URL = 'https://github.com/gmzsebastian/trig_slsne_cand_tns_ps1_north'
CODE_TAG = '0.4.0'
MODE = 'singular'

# ${DUE_ROOT} is written as is in the meta file. To make folders it is
# replaced by the DUE_ROOT environment variable if set, else by this
DUE_ROOT = '/uufs/chpc.utah.edu/common/home/sdss10/sdss6work/due'
OUTPUT_BASE = '${DUE_ROOT}/selectors/' + CHPC_USERNAME + '/' + SELECTOR

# Where the TNS list and the ALeRCE answers are kept between runs, so that
# a run only asks for what can have changed. A relative path is taken from
# the folder of this script. Delete the folder to start again from nothing
CACHE_DIR = 'cache'

# Decimals of the MJD used to name the run folder. 0 gives one folder per
# day, and a second run on the same day replaces the first
TIMESTAMP_DECIMALS = 0

# --- Which transients are looked at ----------------------------------------
# Days since the TNS discovery date
DISCOVERY_WINDOW_DAYS = 90
# PS1 stops at Dec = -30
DEC_MIN = -30.0
# Minimum |b| in degrees, 0 for no cut. Objects with no catalog source at all
# within SEARCH_RADIUS are never selected (that is missing coverage, not a
# missing host), so this is only needed to drop the Galactic plane on purpose
GAL_B_MIN = 0.0
TNS_PREFIXES = ('AT', 'SN')
# If True, anything that has a classification on TNS is dropped, SLSNe
# included, so only unclassified transients are targets. Set to False to
# trigger on transients whether they are classified or not
DROP_CLASSIFIED = True
# Only run this many transients, 0 for all. For testing
MAX_OBJECTS = 0

# --- Selection (the nominal strategy) --------------------------------------
PCC_THRESHOLD = 0.05
DM_THRESHOLD = 1.5
# Days from the first significant detection to the brightest one so far that
# move a nominal trigger up to the under-guide tier
RISE_THRESHOLD = 15.0
# Only detections within this many days of the first one count for the peak
# and the rise time, as in FLEET (phase_max)
PEAK_WINDOW = 90.0
# Detections with a larger error than this (S/N below ~5) are not used for
# the first detection, the rise time, or the last detection
RISE_MAX_ERROR = 0.2
# A transient stays on the list while its last significant ZTF detection is
# at most this many days old
RECENT_DETECTION_DAYS = 20.0
# Optional star filter: drop a transient if the closest catalog source is
# within STAR_RADIUS arcsec and has a PS1 point-source score >= PS_SCORE_MIN
USE_STAR_FILTER = False
STAR_RADIUS = 1.0
PS_SCORE_MIN = 0.83

# --- Transients without a ZTF light curve ----------------------------------
# A growing share of TNS transients has no public ZTF light curve. If True,
# those are tested with the TNS discovery magnitude in place of the ZTF peak
# (no rise time), and stay on the list for FALLBACK_ACTIVE_DAYS after
# discovery. If False they are skipped
USE_TNS_FALLBACK = False
FALLBACK_ACTIVE_DAYS = 30.0
# TNS discovery filters compared to the host g magnitude, all others use r
G_LIKE_FILTERS = ('g', 'cyan', 'c', 'B', 'V', 'u', 'U')

# --- Merit -----------------------------------------------------------------
MERIT_UNDERGUIDE = 1.0
MERIT_NOMINAL = 0.6
MERIT_FALLBACK = 0.4
# Within a tier the merit drops by up to this much from the longest rise to
# the shortest, so that no two targets have the same merit
MERIT_SPREAD = 0.05

# --- What is asked of the telescope ----------------------------------------
CADENCE = 'dark_1x4'
N_EXPOSURES = 4
DARK_ONLY = True
FIBER_TYPE = 'BOSS'
# Targets can be observed from now until this many days from now. A singular
# Selector rewrites the whole list every run, so this only matters if runs
# are missed
OBSERVE_WINDOW_DAYS = 14.0
# Brightness classes of the output format: F is fainter than FAINT_LIMIT,
# B is brighter than BRIGHT_LIMIT, I is in between. Uses the total light,
# brightest ZTF detection plus the whole host
FAINT_LIMIT = 16.0
BRIGHT_LIMIT = 13.0
IR_BRIGHTNESS = 'F'

# --- TNS and ALeRCE --------------------------------------------------------
# The public TNS search. It needs no API key, and is the same query Ben
# Rose's Selector makes. The answer comes in pages of TNS_PAGE_SIZE objects,
# with TNS_WAIT seconds between pages because TNS limits how fast it is asked
TNS_SEARCH_URL = 'https://www.wis-tns.org/search'
TNS_PAGE_SIZE = 500
TNS_WAIT = 10.0
TNS_MAX_PAGES = 200
# If TNS refuses a page (status 403 or 429 when it is asked too fast, or a
# server error), wait TNS_RETRY_WAIT seconds times the attempt number and
# ask for the same page again, up to TNS_RETRIES times
TNS_RETRIES = 4
TNS_RETRY_WAIT = 60.0
# The TNS list is kept in CACHE_DIR. Most runs only ask TNS for the objects
# discovered in the last TNS_RECENT_DAYS (one page) and merge them in. The
# whole DISCOVERY_WINDOW_DAYS is downloaded again once the last full download
# is TNS_FULL_REFRESH_DAYS old, which is also when classifications of older
# objects are picked up. If a full download fails, the cached list plus the
# last TNS_RECENT_DAYS is used, and the full download is tried again next run
TNS_RECENT_DAYS = 5
TNS_FULL_REFRESH_DAYS = 7
# TNS asks scripts to say who they are. As in Ben Rose's Selector, these are
# placeholders: the public search then needs no API key (a real bot ID gives a 401)
TNS_BOT_ID = 'your_bot_id'
TNS_BOT_NAME = 'your_bot_name'
# Cone search radius for the ZTF object, arcsec
ACCEPTANCE_RADIUS = 3.0
DOWNLOAD_FORCED = True
# Forced photometry with a larger error than this is dropped, as in FLEET
FORCED_MAX_MAGERR = 1.0
# Parallel ALeRCE queries. With 8, ALeRCE slowed down after the first 500
# objects (each query ~4 times slower) and 27% of the queries failed
ALERCE_THREADS = 3
ALERCE_RETRIES = 2
# Retry n of a failed query waits n times this many seconds
ALERCE_RETRY_WAIT = 10.0
# The ALeRCE answers are kept in CACHE_DIR, and a run only asks again about
# the transients whose answer can have changed:
#     new, or the last query failed                         every run
#     ZTF light curve with a detection in the last OK_ACTIVE_DAYS   every run
#     ZTF light curve with older detections only            every OK_REFRESH_DAYS
#     no ZTF object, discovered in the last NO_ZTF_RECHECK_DAYS
#                                                           every NO_ZTF_REFRESH_DAYS
#     no ZTF object, discovered earlier                     never again
OK_ACTIVE_DAYS = 30.0
OK_REFRESH_DAYS = 7.0
NO_ZTF_RECHECK_DAYS = 30.0
NO_ZTF_REFRESH_DAYS = 3.0
# Minutes of ALeRCE queries per run, so the job stays inside its Slurm time
# limit. The queries are made in the order above (new ones first, newest
# discovery first). Transients not reached keep their cached answer; those
# never asked about wait for the next run (only while the cache first fills)
ALERCE_TIME_BUDGET = 30.0
# If more than this fraction of the transients have no ALeRCE answer (failed,
# with nothing cached to fall back on), or the database queries fail, nothing
# is written, so the previous list stays active instead of a truncated one.
# Transients still waiting for their first query are not counted
MAX_FAILED_FRACTION = 0.05

# --- sdss6db ---------------------------------------------------------------
DB_HOST = 'operations.sdss.org'
DB_NAME = 'sdss6db'
DB_USER = 'sdss_user'
# Transients per query
DB_BATCH = 200
# Arcsec
SEARCH_RADIUS = 60.0

# Schema of the TRIGGER catalogs in sdss6db (renamed from 'trigger', Dec 2026)
DB_SCHEMA = 'triggerdb'
# Name used by FLEET : column in the table. The table columns are mixed-case
# and are quoted in the queries, so they must match the database exactly
PS1_TABLE = f'{DB_SCHEMA}.ps1_stack_object'
PS1_RA = 'raStack'
PS1_DEC = 'decStack'
PS1_COLUMNS = {
    'objID_3pi': 'objID', 'raStack_3pi': 'raStack', 'decStack_3pi': 'decStack',
    'gKronMag_3pi': 'gKronMag', 'rKronMag_3pi': 'rKronMag', 'iKronMag_3pi': 'iKronMag',
    'gPSFMag_3pi': 'gPSFMag', 'rPSFMag_3pi': 'rPSFMag', 'iPSFMag_3pi': 'iPSFMag',
    'rKronRad_3pi': 'rKronRad', 'iKronRad_3pi': 'iKronRad',
}
SDSS_TABLE = f'{DB_SCHEMA}.sdss_dr13_photoobj'
SDSS_RA = 'ra'
SDSS_DEC = 'dec'
SDSS_COLUMNS = {
    'objID_sdss': 'objID', 'ra_sdss': 'ra', 'dec_sdss': 'dec',
    'modelMag_g_sdss': 'modelMag_g', 'modelMag_r_sdss': 'modelMag_r', 'modelMag_i_sdss': 'modelMag_i',
    'psfMag_g_sdss': 'psfMag_g', 'psfMag_r_sdss': 'psfMag_r', 'psfMag_i_sdss': 'psfMag_i',
    'petroR50_r_sdss': 'petroR50_r', 'petroR50_i_sdss': 'petroR50_i',
    'type_sdss': 'type', 'clean_sdss': 'clean',
}
# Only read if USE_STAR_FILTER is True
PSC_TABLE = f'{DB_SCHEMA}.ps1_psc'
PSC_OBJID = 'objid'
PSC_SCORE = 'ps_score'

# --- Host association, the same defaults as FLEET's predict() --------------
MATCH_RADIUS_ARCSEC = 1.5      # PS1 and SDSS rows closer than this are one source
PCC_FILTER = 'i'
PCC_FILTER_ALTERNATIVE = 'r'
NEIGHBORS = 20
MINIMUM_HALFLIGHT = 0.7
STAR_SEPARATION = 1.0
STAR_CUT = 0.1
PCC_PCC_THRESHOLD = 0.02
PCC_DISTANCE_THRESHOLD = 8.0
# Bands used for the star/galaxy nature. FLEET uses every band it has, the
# database only has g, r and i
NATURE_BANDS_PS1 = ('g', 'r', 'i')
NATURE_BANDS_SDSS = ('g', 'r', 'i')

# FLEET's star/galaxy reference (fleet/classification_catalog.dat). Looked
# for next to this script, and downloaded from the FLEET repository if missing
CLASSIFICATION_FILE = 'classification_catalog.dat'
CLASSIFICATION_URL = 'https://raw.githubusercontent.com/gmzsebastian/FLEET/master/fleet/classification_catalog.dat'

# Where the SFD dust maps are kept, downloaded on the first run (~130 MB)
DUSTMAP_DIR = '~/dustmaps'
# Where the two SFD map files are downloaded from, once. The dustmaps
# package's own download (Harvard Dataverse) is refused from Utah, so they
# come from a copy of the original files on GitHub
SFD_URL = 'https://github.com/kbarbary/sfddata/raw/master/'

# ---------------------------------------------------------------------------
# Constants, from FLEET
# ---------------------------------------------------------------------------

# Magnitude given to a host with no magnitude in a band (host_limit)
HOST_LIMIT = {'g': 23.64, 'r': 23.27, 'i': 22.81}
# PSF magnitudes fainter than these are not used for the star/galaxy nature
SURVEY_LIMITS = {'gPSFMag_3pi': 23.64, 'rPSFMag_3pi': 23.27, 'iPSFMag_3pi': 22.81,
                 'zPSFMag_3pi': 22.44, 'yPSFMag_3pi': 22.86,
                 'psfMag_u_sdss': 23.42, 'psfMag_g_sdss': 23.17, 'psfMag_r_sdss': 22.59,
                 'psfMag_i_sdss': 22.04, 'psfMag_z_sdss': 21.58}
# A_lambda / E(B-V) for the Gordon et al. (2023) law with R_V = 3.1 at the
# central wavelengths FLEET uses, i.e. -2.5 log10(G23(Rv=3.1).extinguish(wave, Ebv=1))
EXTINCTION = {'ps1_g': 3.70750, 'ps1_r': 2.71331, 'ps1_i': 2.02239,
              'sdss_g': 3.80688, 'sdss_r': 2.72070, 'sdss_i': 2.04127,
              'ztf_g': 3.75125, 'ztf_r': 2.59937}

HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / pathlib.Path(CACHE_DIR).expanduser()
UTAH = ZoneInfo('America/Denver')

_reference = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def now_mjd():
    return time.time() / 86400.0 + 40587.0


def separation_arcsec(ra, dec, ra0, dec0):
    """Great-circle separation in arcsec between arrays and one position."""
    ra, dec, ra0, dec0 = (np.radians(np.asarray(x, dtype=float)) for x in (ra, dec, ra0, dec0))
    sin_dec = np.sin((dec - dec0) / 2.0)
    sin_ra = np.sin((ra - ra0) / 2.0)
    a = sin_dec ** 2 + np.cos(dec) * np.cos(dec0) * sin_ra ** 2
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * 3600.0


def galactic_latitude(ra, dec):
    """Galactic latitude in degrees (J2000)."""
    ra, dec = np.radians(np.asarray(ra, dtype=float)), np.radians(np.asarray(dec, dtype=float))
    ra_pole, dec_pole = np.radians(192.85948), np.radians(27.12825)
    sin_b = np.sin(dec) * np.sin(dec_pole) + np.cos(dec) * np.cos(dec_pole) * np.cos(ra - ra_pole)
    return np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


def combine_magnitudes(*magnitudes):
    """Magnitude of the summed flux, ignoring missing values."""
    flux = np.zeros(np.shape(magnitudes[0]), dtype=float)
    for magnitude in magnitudes:
        magnitude = np.asarray(magnitude, dtype=float)
        flux = flux + np.where(np.isfinite(magnitude), 10.0 ** (-0.4 * magnitude), 0.0)
    with np.errstate(divide='ignore'):
        return np.where(flux > 0, -2.5 * np.log10(flux), np.nan)


class Tee:
    """Print to the screen and to the log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


# ---------------------------------------------------------------------------
# Host association, ported from fleet/catalog.py
# ---------------------------------------------------------------------------

def load_reference():
    """FLEET's star/galaxy reference catalog, downloaded once if missing."""
    global _reference
    if _reference is None:
        path = HERE / CLASSIFICATION_FILE
        if not path.exists():
            import requests
            print(f'Downloading {CLASSIFICATION_FILE} from the FLEET repository ...')
            response = requests.get(CLASSIFICATION_URL, timeout=300)
            response.raise_for_status()
            path.write_bytes(response.content)
        _reference = pd.read_csv(path, sep=r'\s+')
    return _reference


def catalog_arrays(catalog):
    """The numeric columns of a catalog as float arrays. A column that does
    not exist stays out, because FLEET behaves differently for a column that
    is missing and for one that is all nan."""
    arrays = {}
    for column in catalog.columns:
        if column.endswith(('_3pi', '_sdss')) or column in ('ra_matched', 'dec_matched', 'object_nature', 'separation'):
            arrays[column] = pd.to_numeric(catalog[column], errors='coerce').to_numpy(dtype=float, na_value=np.nan).copy()
    return arrays


def correct_extinction(arrays, ebv):
    """Subtract the Galactic extinction from every magnitude, in place."""
    for band in 'gri':
        for column in (f'{band}PSFMag_3pi', f'{band}KronMag_3pi'):
            if column in arrays:
                arrays[column] = arrays[column] - EXTINCTION[f'ps1_{band}'] * ebv
        for column in (f'psfMag_{band}_sdss', f'modelMag_{band}_sdss'):
            if column in arrays:
                arrays[column] = arrays[column] - EXTINCTION[f'sdss_{band}'] * ebv


def galaxyness(psf, kron, limit, reference, psf_key, kron_key):
    """FLEET's calc_galaxyness: the fraction of the NEIGHBORS nearest
    reference sources, in PSF magnitude and PSF - Kron magnitude, that are
    galaxies."""
    psf = psf.copy()
    psf[psf > limit] = np.nan
    delta = psf - kron
    out = np.full(len(psf), np.nan)
    good = np.isfinite(delta)
    if not good.any():
        return out
    reference_psf = reference[psf_key].to_numpy(dtype=float)
    reference_delta = reference_psf - reference[kron_key].to_numpy(dtype=float)
    distance = ((reference_psf[:, None] - psf[good][None, :]) ** 2 +
                (reference_delta[:, None] - delta[good][None, :]) ** 2)
    closest = np.argpartition(distance, NEIGHBORS, axis=0)[:NEIGHBORS]
    is_galaxy = reference['Nature'].to_numpy(dtype=float)[closest] == 1.0
    out[good] = is_galaxy.sum(axis=0) / NEIGHBORS
    return out


def calculate_nature(arrays, n_rows):
    """FLEET's calculate_nature: 0 is a star, 1 is a galaxy, 0.5 is unknown."""
    reference = load_reference()
    values = []
    for band in NATURE_BANDS_PS1:
        psf_key, kron_key = f'{band}PSFMag_3pi', f'{band}KronMag_3pi'
        if psf_key in arrays and kron_key in arrays:
            values.append(galaxyness(arrays[psf_key], arrays[kron_key], SURVEY_LIMITS[psf_key],
                                     reference, psf_key, kron_key))
    for band in NATURE_BANDS_SDSS:
        psf_key, kron_key = f'psfMag_{band}_sdss', f'modelMag_{band}_sdss'
        if psf_key in arrays and kron_key in arrays:
            values.append(galaxyness(arrays[psf_key], arrays[kron_key], SURVEY_LIMITS[psf_key],
                                     reference, psf_key, kron_key))
    if not values:
        return np.full(n_rows, 0.5)
    values = np.array(values)
    count = np.isfinite(values).sum(axis=0)
    nature = np.where(count > 0, np.nansum(values, axis=0) / np.maximum(count, 1), 0.5)
    return nature


def host_magnitude(arrays, band, n_rows, fill=True):
    """FLEET's get_host_mag(type='kron'): the mean of the PS1 Kron and SDSS
    model magnitudes, the PSF magnitude if neither exists, and the survey
    limit if there is no magnitude at all."""
    kron = [arrays[column] for column in (f'{band}KronMag_3pi', f'modelMag_{band}_sdss') if column in arrays]
    if kron:
        kron = np.array(kron)
        count = np.isfinite(kron).sum(axis=0)
        magnitude = np.where(count > 0, np.nansum(np.where(np.isfinite(kron), kron, 0.0), axis=0) / np.maximum(count, 1),
                             np.nan)
    else:
        magnitude = np.full(n_rows, np.nan)
    for column in (f'{band}PSFMag_3pi', f'psfMag_{band}_sdss'):
        if column in arrays:
            missing = ~np.isfinite(magnitude)
            magnitude[missing] = arrays[column][missing]
    if fill:
        magnitude[~np.isfinite(magnitude)] = HOST_LIMIT[band]
    return magnitude


def sersic_normalization(sersic_n):
    """Kron radius / half-light radius for a Sersic profile of index n, as in
    FLEET's get_halflight. FLEET multiplies by a ratio of incomplete gamma
    functions evaluated at 100,000 arcsec, which is 1 to better than 1e-4
    for n <= 10, so it is left out."""
    sersic_n = np.asarray(sersic_n, dtype=float)
    b_n = 1.9992 * sersic_n - 0.3271
    gamma = np.vectorize(lambda n: math.gamma(3 * n) / math.gamma(2 * n) if np.isfinite(n) and n > 0 else np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (2.5 / b_n ** sersic_n) * gamma(sersic_n)


def default_radius(magnitude):
    """FLEET's default_radius: the typical half-light radius at a magnitude."""
    return np.clip(196.0 * np.exp(-0.257 * magnitude) - 0.27, MINIMUM_HALFLIGHT, None)


def halflight_radius(arrays, band, magnitude, n_rows):
    """FLEET's get_halflight: PS1 Kron radius over the Sersic normalization
    (n = 0.5 if there is no Sersic index), SDSS petroR50 only if the catalog
    has no PS1 radius column at all, default_radius where there is nothing."""
    if f'{band}KronRad_3pi' in arrays:
        if f'{band}SerNu_3pi' in arrays:
            sersic_n = arrays[f'{band}SerNu_3pi'].copy()
            sersic_n[np.isnan(sersic_n)] = 0.5
        else:
            sersic_n = np.full(n_rows, 0.5)
        radius = arrays[f'{band}KronRad_3pi'] / sersic_normalization(sersic_n)
    elif f'petroR50_{band}_sdss' in arrays:
        radius = arrays[f'petroR50_{band}_sdss'].copy()
    else:
        radius = np.full(n_rows, np.nan)
    missing = np.isnan(radius)
    radius[missing] = default_radius(magnitude[missing])
    return radius


def chance_coincidence(separation, size, magnitude):
    """FLEET's calculate_coincidence (Berger 2010 galaxy number density)."""
    sigma = 10 ** (0.33 * (magnitude - 24) - 2.44) / (0.33 * np.log(10))
    effective_radius = np.sqrt(np.abs(separation) ** 2 + 4 * np.abs(size) ** 2)
    return 1 - np.exp(-np.pi * effective_radius ** 2 * sigma)


def host_association(catalog, ra_deg, dec_deg, ebv, use_stored_nature=False):
    """The best host of a transient, FLEET's catalog_operations followed by
    get_best_host.

    catalog is a table of the sources around the transient with FLEET's
    column names (gKronMag_3pi, modelMag_r_sdss, ra_matched, ...). ebv is the
    SFD E(B-V) at the transient. If use_stored_nature is True an existing
    object_nature column is used, as FLEET does for a cached catalog.

    Returns a dictionary. host_Pcc is nan and the host magnitudes are the
    survey limits if no source can be a host.
    """
    n_rows = len(catalog)
    out = dict(n_sources=n_rows, best_host=-1, host_Pcc=np.nan, host_g=HOST_LIMIT['g'], host_r=HOST_LIMIT['r'],
               host_g_raw=np.nan, host_r_raw=np.nan, host_separation=np.nan, host_radius=np.nan,
               host_nature=np.nan, near_sep=np.nan, near_ps_score=np.nan, near_type_sdss=np.nan,
               host_forced=False)
    if n_rows == 0:
        return out

    arrays = catalog_arrays(catalog)
    raw = {key: value.copy() for key, value in arrays.items()}
    correct_extinction(arrays, ebv)

    if use_stored_nature and 'object_nature' in arrays:
        nature = arrays['object_nature']
    else:
        nature = calculate_nature(arrays, n_rows)

    separation = separation_arcsec(arrays['ra_matched'], arrays['dec_matched'], ra_deg, dec_deg)

    magnitude = host_magnitude(arrays, PCC_FILTER, n_rows)
    magnitude_alternative = host_magnitude(arrays, PCC_FILTER_ALTERNATIVE, n_rows)
    radius = halflight_radius(arrays, PCC_FILTER, magnitude, n_rows)
    radius_alternative = halflight_radius(arrays, PCC_FILTER_ALTERNATIVE, magnitude_alternative, n_rows)
    pcc = chance_coincidence(separation, radius, magnitude)
    pcc_alternative = chance_coincidence(separation, radius_alternative, magnitude_alternative)
    missing = np.isnan(pcc)
    pcc[missing] = pcc_alternative[missing]
    radius[np.isnan(radius)] = radius_alternative[np.isnan(radius)]

    # The source closest to the transient, for the star filter
    if np.any(np.isfinite(separation)):
        near = int(np.nanargmin(separation))
        out['near_sep'] = float(separation[near])
        for key, column in (('near_ps_score', 'ps_score_3pi'), ('near_type_sdss', 'type_sdss')):
            if column in arrays:
                out[key] = float(arrays[column][near])

    # get_best_host. A star can only be the host if it is on top of the transient
    usable = ((nature <= STAR_CUT) & (separation < STAR_SEPARATION)) | (nature > STAR_CUT)
    usable &= np.isfinite(pcc)
    if not usable.any():
        return out
    best = np.where(usable)[0][np.argmin(pcc[usable])]
    best_pcc = pcc[best]
    # If the best host is far away and not convincing, prefer a close one
    if (separation[best] > PCC_DISTANCE_THRESHOLD) and (best_pcc > PCC_PCC_THRESHOLD):
        close = usable & (separation <= PCC_DISTANCE_THRESHOLD)
        if close.any():
            best_pcc = pcc[close].min()
    # A very bright SDSS galaxy with a low Pcc wins
    if 'modelMag_r_sdss' in arrays and 'type_sdss' in arrays:
        bright = (usable & (arrays['modelMag_r_sdss'] < 16) &
                  ((arrays['type_sdss'] == 0) | (arrays['type_sdss'] == 3)) & (pcc < PCC_PCC_THRESHOLD))
        if bright.any():
            bright_pcc = pcc[bright].min()
            if bright_pcc != best_pcc:
                out['host_forced'] = True
                best_pcc = bright_pcc
    best = int(np.where(pcc == best_pcc)[0][0])

    out.update(best_host=best, host_Pcc=float(pcc[best]), host_separation=float(separation[best]),
               host_radius=float(radius[best]), host_nature=float(nature[best]),
               host_g=float(host_magnitude(arrays, 'g', n_rows)[best]),
               host_r=float(host_magnitude(arrays, 'r', n_rows)[best]),
               host_g_raw=float(host_magnitude(raw, 'g', n_rows, fill=False)[best]),
               host_r_raw=float(host_magnitude(raw, 'r', n_rows, fill=False)[best]))
    return out


def merge_ps1_sdss(ps1, sdss):
    """FLEET's merge_two_catalogs: PS1 and SDSS rows that are each other's
    nearest neighbour within MATCH_RADIUS_ARCSEC become one source."""
    ps1 = ps1.reset_index(drop=True)
    sdss = sdss.reset_index(drop=True)
    if len(ps1) == 0 and len(sdss) == 0:
        return pd.DataFrame()
    if len(ps1) == 0:
        return sdss.assign(ra_matched=sdss['ra_sdss'], dec_matched=sdss['dec_sdss'])
    if len(sdss) == 0:
        return ps1.assign(ra_matched=ps1['raStack_3pi'], dec_matched=ps1['decStack_3pi'])

    ps1_ra, ps1_dec = ps1['raStack_3pi'].to_numpy(float), ps1['decStack_3pi'].to_numpy(float)
    sdss_ra, sdss_dec = sdss['ra_sdss'].to_numpy(float), sdss['dec_sdss'].to_numpy(float)
    cos_dec = np.cos(np.radians(np.nanmean(ps1_dec)))
    delta_ra = ((sdss_ra[None, :] - ps1_ra[:, None] + 180) % 360 - 180) * cos_dec
    distance = np.hypot(delta_ra, sdss_dec[None, :] - ps1_dec[:, None]) * 3600.0
    nearest_sdss = distance.argmin(axis=1)
    nearest_ps1 = distance.argmin(axis=0)
    rows = np.arange(len(ps1))
    matched = (distance[rows, nearest_sdss] < MATCH_RADIUS_ARCSEC) & (nearest_ps1[nearest_sdss] == rows)

    ps1_index = rows[matched]
    sdss_index = nearest_sdss[matched]
    both = pd.concat([ps1.iloc[ps1_index].reset_index(drop=True), sdss.iloc[sdss_index].reset_index(drop=True)], axis=1)
    offset = (sdss_ra[sdss_index] - ps1_ra[ps1_index] + 180) % 360 - 180
    both['ra_matched'] = (ps1_ra[ps1_index] + offset / 2.0) % 360
    both['dec_matched'] = (ps1_dec[ps1_index] + sdss_dec[sdss_index]) / 2.0

    ps1_only = ps1.iloc[rows[~matched]]
    ps1_only = ps1_only.assign(ra_matched=ps1_only['raStack_3pi'], dec_matched=ps1_only['decStack_3pi'])
    sdss_only = sdss.drop(index=sdss_index)
    sdss_only = sdss_only.assign(ra_matched=sdss_only['ra_sdss'], dec_matched=sdss_only['dec_sdss'])
    parts = [part for part in (both, ps1_only, sdss_only) if len(part)]
    merged = pd.concat(parts, ignore_index=True)
    return merged[np.isfinite(merged['ra_matched'].to_numpy(float))].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Light curve
# ---------------------------------------------------------------------------

def lightcurve_metrics(lightcurve):
    """Peak magnitudes and rise time, as in as5_build_table.py.

    lightcurve has one row per epoch with MJD, Mag (corrected for Galactic
    extinction), Raw (not corrected), MagErr, Filter and UL (True for a
    non-detection). Returns None if there is no g or r detection.

        peak_g, peak_r     brightest detection within PEAK_WINDOW days of the
                           first detection, corrected for extinction
        rise_days          days from the first significant detection (error
                           <= RISE_MAX_ERROR) to the brightest one
        n_det              number of significant detections
        last_mjd           MJD of the last significant detection at any time
        bright_raw_g/r     brightest uncorrected magnitude, for the fiber
                           brightness class
        last_mag/err/mjd_g/r   the most recent significant detection in each
                           band, uncorrected, for the sel_mag columns
    """
    table = lightcurve[lightcurve['Filter'].isin(['g', 'r']) & ~lightcurve['UL'].astype(bool)]
    table = table.dropna(subset=['MJD', 'Mag']).sort_values('MJD', kind='stable')
    if len(table) == 0:
        return None
    out = {}
    significant = table[table['MagErr'] <= RISE_MAX_ERROR]
    out['last_mjd'] = significant['MJD'].max() if len(significant) else np.nan
    for band in 'gr':
        rows = significant[significant['Filter'] == band]
        last = rows.iloc[-1] if len(rows) else None
        out[f'last_mag_{band}'] = last['Raw'] if last is not None else np.nan
        out[f'last_err_{band}'] = last['MagErr'] if last is not None else np.nan
        out[f'last_mjd_{band}'] = last['MJD'] if last is not None else np.nan

    table = table[table['MJD'] - table['MJD'].min() < PEAK_WINDOW]
    for band in 'gr':
        rows = table[table['Filter'] == band]
        out[f'peak_{band}'] = rows['Mag'].min() if len(rows) else np.nan
        out[f'bright_raw_{band}'] = rows['Raw'].min() if len(rows) else np.nan
    good = table[table['MagErr'] <= RISE_MAX_ERROR]
    if len(good):
        good = good[good['MJD'] - good['MJD'].min() < PEAK_WINDOW]
        out['first_mjd'] = good['MJD'].min()
        out['rise_days'] = good['MJD'].iloc[int(np.argmin(good['Mag'].to_numpy()))] - out['first_mjd']
    else:
        out['first_mjd'] = np.nan
        out['rise_days'] = np.nan
    out['n_det'] = len(good)
    return out


# ---------------------------------------------------------------------------
# TNS
# ---------------------------------------------------------------------------

def sexagesimal_to_degrees(text, hours=False):
    """'12:34:56.7' (hours if hours=True) or '-12:34:56.7' to degrees. A plain
    number is taken as degrees. nan if it cannot be read."""
    try:
        text = str(text).strip()
        if ':' not in text:
            return float(text)
        sign = -1.0 if text.startswith('-') else 1.0
        first, second, third = (float(part) for part in text.lstrip('+-').split(':'))
    except ValueError:
        return np.nan
    return sign * (first + second / 60.0 + third / 3600.0) * (15.0 if hours else 1.0)


class TNSRefused(Exception):
    """TNS did not answer, after every retry."""


def download_tns(window_days):
    """Every TNS object discovered in the last window_days, from the public
    TNS search, which needs no API key. This is the query Ben Rose's Selector
    (trig_sn_young) makes, without its limit to three reporting groups.
    Raises TNSRefused if a page is refused TNS_RETRIES + 1 times."""
    import requests
    needed = ('Name', 'RA', 'DEC', 'Obj. Type', 'Discovery Date (UT)', 'Discovery Filter', 'Discovery Mag/Flux')
    headers = {'User-Agent': f'tns_marker{{"tns_id":{TNS_BOT_ID},"type":"bot","name":"{TNS_BOT_NAME}"}}'}
    print(f'Asking TNS for the objects discovered in the last {window_days:g} days ...')
    pages = []
    for page in range(TNS_MAX_PAGES):
        url = (f'{TNS_SEARCH_URL}?discovered_period_value={int(math.ceil(window_days))}&discovered_period_units=days'
               f'&format=csv&num_page={TNS_PAGE_SIZE}&page={page}')
        problem = ''
        for attempt in range(TNS_RETRIES + 1):
            try:
                response = requests.get(url, headers=headers, timeout=300)
                if response.status_code == 200:
                    break
                problem = f'status {response.status_code}'
            except requests.RequestException as error:
                problem = f'{type(error).__name__}: {error}'
            if attempt < TNS_RETRIES:
                wait = TNS_RETRY_WAIT * (attempt + 1)
                print(f'  page {page}: {problem}, asking again in {wait:.0f} s')
                time.sleep(wait)
        else:
            raise TNSRefused(f'TNS answered page {page} with {problem}, {TNS_RETRIES + 1} times')
        # After the last page TNS sends nothing, or only the column names
        if not response.text.strip():
            break
        rows = pd.read_csv(io.StringIO(response.text), dtype=str, keep_default_na=False)
        if len(rows) == 0:
            break
        missing = [column for column in needed if column not in rows.columns]
        if missing:
            sys.exit(f'The TNS answer has no column {missing}, it has {list(rows.columns)}. '
                     'Nothing written, the previous list stays active.')
        pages.append(rows)
        print(f'  page {page}: {len(rows)} objects')
        if len(rows) < TNS_PAGE_SIZE:
            break
        time.sleep(TNS_WAIT)
    if not pages:
        raise TNSRefused('TNS returned no objects')
    found = pd.concat(pages, ignore_index=True)

    # Names come as "AT 2026abc" or "SN 2026abc", coordinates as
    # hh:mm:ss and dd:mm:ss, and the filter as "r-ZTF" or "orange-ATLAS"
    name = found['Name'].str.strip().str.extract(r'^([A-Za-z]*)\s*(\S+)$')
    table = pd.DataFrame({
        'name_prefix': name[0], 'name': name[1], 'type': found['Obj. Type'].str.strip(),
        'ra': [sexagesimal_to_degrees(value, hours=True) for value in found['RA']],
        'declination': [sexagesimal_to_degrees(value) for value in found['DEC']],
        'discoverydate': found['Discovery Date (UT)'], 'discoverymag': found['Discovery Mag/Flux'],
        'filter': found['Discovery Filter'].str.split('-').str[0].str.strip(),
        'reporting_group': found['Reporting Group/s'] if 'Reporting Group/s' in found else '',
        'internal_names': found['Disc. Internal Name'] if 'Disc. Internal Name' in found else ''})
    print(f'  {len(table)} objects')
    return table


def save_tns_cache(table, mjd_now):
    """Keep the TNS list for the next run, without objects that have left
    the discovery window."""
    date = pd.to_datetime(table['discoverydate'], errors='coerce')
    mjd = (date - pd.Timestamp('1858-11-17')) / pd.Timedelta(days=1)
    keep = ~(mjd < mjd_now - DISCOVERY_WINDOW_DAYS - 1).to_numpy()
    temporary = CACHE / 'tns_list.csv.tmp'
    table[keep].to_csv(temporary, index=False)
    temporary.replace(CACHE / 'tns_list.csv')


def tns_list(mjd_now):
    """The TNS list for this run: the cached list plus the last
    TNS_RECENT_DAYS, or a full download when one is due (see
    TNS_FULL_REFRESH_DAYS)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    stamp_file = CACHE / 'tns_full_download_mjd.txt'
    cached, full_mjd = None, -np.inf
    if (CACHE / 'tns_list.csv').exists() and stamp_file.exists():
        try:
            cached = pd.read_csv(CACHE / 'tns_list.csv', dtype=str, keep_default_na=False)
            full_mjd = float(stamp_file.read_text().strip())
        except Exception as problem:
            print(f'The cached TNS list could not be read ({problem}), so all of it is downloaded again')
            cached, full_mjd = None, -np.inf

    if cached is None or mjd_now - full_mjd >= TNS_FULL_REFRESH_DAYS:
        try:
            table = download_tns(DISCOVERY_WINDOW_DAYS)
            save_tns_cache(table, mjd_now)
            stamp_file.write_text(f'{mjd_now:.5f}\n')
            return table
        except TNSRefused as problem:
            if cached is None:
                sys.exit(f'{problem}. There is no cached TNS list yet. Nothing written, the previous list stays active.')
            print(f'{problem}. Using the cached list instead (full download {mjd_now - full_mjd:.1f} days ago), '
                  f'plus the last {TNS_RECENT_DAYS:g} days. The full download is tried again next run')
    else:
        print(f'Using the cached TNS list (full download {mjd_now - full_mjd:.1f} days ago), '
              f'plus the last {TNS_RECENT_DAYS:g} days')
    try:
        recent = download_tns(TNS_RECENT_DAYS)
    except TNSRefused as problem:
        sys.exit(f'{problem}. Nothing written, the previous list stays active.')
    # The recent rows go first, so that their name prefix and classification win
    table = pd.concat([recent, cached], ignore_index=True).drop_duplicates('name', keep='first')
    table = table.reset_index(drop=True)
    save_tns_cache(table, mjd_now)
    print(f'  {len(table)} objects with the cached list')
    return table


def select_recent(tns, mjd_now):
    """The transients this run looks at."""
    table = tns.copy()
    table['ra'] = pd.to_numeric(table['ra'], errors='coerce')
    table['dec'] = pd.to_numeric(table['declination'], errors='coerce')
    date = pd.to_datetime(table['discoverydate'], errors='coerce')
    table['discovery_mjd'] = (date - pd.Timestamp('1858-11-17')) / pd.Timedelta(days=1)
    table['discovery_mag'] = pd.to_numeric(table['discoverymag'], errors='coerce')
    table['type'] = table['type'].str.strip()
    keep = (table['name_prefix'].isin(TNS_PREFIXES) & table['ra'].notna() & table['dec'].notna() &
            (table['discovery_mjd'] > mjd_now - DISCOVERY_WINDOW_DAYS) & (table['discovery_mjd'] <= mjd_now + 1) &
            (table['dec'] > DEC_MIN) & ((table['type'] == '') | (not DROP_CLASSIFIED)))
    table = table[keep].drop_duplicates('name')
    if GAL_B_MIN > 0:
        table = table[np.abs(galactic_latitude(table['ra'], table['dec'])) >= GAL_B_MIN]
    table = table.sort_values('discovery_mjd', ascending=False).reset_index(drop=True)
    columns = ['name', 'name_prefix', 'type', 'ra', 'dec', 'discovery_mjd', 'discovery_mag', 'filter',
               'reporting_group', 'internal_names']
    return table[columns]


# ---------------------------------------------------------------------------
# ALeRCE
# ---------------------------------------------------------------------------

def fetch_ztf(task):
    """The ZTF light curve of one transient from ALeRCE, the way FLEET gets
    it: the closest object within ACCEPTANCE_RADIUS, its alert detections
    and non-detections, and its forced photometry.

    Returns (name, ztf_name, status, light curve). status is 'ok', 'no_ztf'
    if ALeRCE has no object there, or 'error' if the queries failed.
    """
    name, ra_deg, dec_deg = task
    from alerce.core import Alerce
    filters = {'1': 'g', '2': 'r', '3': 'i', '1.0': 'g', '2.0': 'r', '3.0': 'i'}
    error = ''
    for attempt in range(ALERCE_RETRIES + 1):
        try:
            # 'legacy' is what this was tested with (and what FLEET uses). Saying so
            # also stops the FutureWarning about the default changing
            client = Alerce(ztf_backend='legacy')
            objects = client.query_objects(ra=ra_deg, dec=dec_deg, radius=ACCEPTANCE_RADIUS, survey='ztf',
                                           format='pandas')
            if objects is None or len(objects) == 0:
                return name, None, 'no_ztf', None
            distance = separation_arcsec(objects['meanra'], objects['meandec'], ra_deg, dec_deg)
            ztf_name = str(objects['oid'].iloc[int(np.argmin(distance))])

            parts = []
            lightcurve = client.query_lightcurve(ztf_name, format='pandas')

            def records(key):
                # A table with one row holding the lists, or a plain dictionary
                if isinstance(lightcurve, pd.DataFrame):
                    return list(lightcurve[key][0]) if key in lightcurve and len(lightcurve) else []
                return lightcurve.get(key) or []

            detections = pd.DataFrame(records('detections'))
            if len(detections):
                parts.append(pd.DataFrame(dict(MJD=detections['mjd'], Raw=detections['magpsf'],
                                               MagErr=detections['sigmapsf'],
                                               Filter=detections['fid'].astype(str).map(filters),
                                               UL=False, Source='Alerce')))
            limits = pd.DataFrame(records('non_detections'))
            if len(limits):
                parts.append(pd.DataFrame(dict(MJD=limits['mjd'], Raw=limits['diffmaglim'], MagErr=-1.0,
                                               Filter=limits['fid'].astype(str).map(filters),
                                               UL=True, Source='Alerce')))
            if DOWNLOAD_FORCED:
                forced = client.query_forced_photometry(ztf_name, format='pandas')
                if forced is not None and len(forced) and 'mag' in forced and 'mjd' in forced:
                    magnitude = pd.to_numeric(forced['mag'], errors='coerce')
                    error_column = pd.to_numeric(forced['e_mag'], errors='coerce') if 'e_mag' in forced else 0.1
                    table = pd.DataFrame(dict(MJD=pd.to_numeric(forced['mjd'], errors='coerce'), Raw=magnitude,
                                              MagErr=error_column, Filter=forced['fid'].astype(str).map(filters),
                                              UL=False, Source='Alerce-forced'))
                    good = (table['MJD'].notna() & (table['Raw'] > 0) & (table['Raw'] < 30) &
                            (table['MagErr'] > 0) & (table['MagErr'] < FORCED_MAX_MAGERR))
                    parts.append(table[good])
            if not parts:
                return name, ztf_name, 'no_ztf', None
            table = pd.concat(parts, ignore_index=True)
            for column in ('MJD', 'Raw', 'MagErr'):
                table[column] = pd.to_numeric(table[column], errors='coerce')
            table = table[table['MJD'].notna() & table['Raw'].notna() & (table['Raw'] > 0)]
            table['MagErr'] = table['MagErr'].fillna(0.1)
            return name, ztf_name, 'ok', table.sort_values('MJD', kind='stable').reset_index(drop=True)
        except Exception as problem:
            error = f'{type(problem).__name__}: {problem}'
            if attempt < ALERCE_RETRIES:
                time.sleep(ALERCE_RETRY_WAIT * (attempt + 1))
    return name, None, 'error', error[:200]


def load_alerce_cache():
    """name: dict(ztf_name, status, lightcurve, queried_mjd) from earlier runs."""
    path = CACHE / 'alerce.pkl'
    if path.exists():
        try:
            with open(path, 'rb') as file:
                return pickle.load(file)
        except Exception as problem:
            print(f'The ALeRCE cache could not be read ({problem}), so it starts again from nothing')
    return {}


def save_alerce_cache(cache, names):
    """Keep the answers for the transients still in the discovery window."""
    CACHE.mkdir(parents=True, exist_ok=True)
    keep = {name: cache[name] for name in names if name in cache}
    temporary = CACHE / 'alerce.pkl.tmp'
    with open(temporary, 'wb') as file:
        pickle.dump(keep, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(CACHE / 'alerce.pkl')


def last_detection(lightcurve):
    if lightcurve is None or not isinstance(lightcurve, pd.DataFrame) or len(lightcurve) == 0:
        return np.nan
    rows = lightcurve[~lightcurve['UL'].astype(bool)]
    return rows['MJD'].max() if len(rows) else np.nan


def query_priority(entry, discovery_mjd, mjd_now):
    """None if the cached answer is still good, else the order in which to ask
    ALeRCE again, lowest first (see OK_ACTIVE_DAYS and the settings below it)."""
    if entry is None:
        return 0
    if entry['status'] == 'error':
        return 1
    age = mjd_now - entry['queried_mjd']
    if entry['status'] == 'ok':
        if mjd_now - last_detection(entry['lightcurve']) <= OK_ACTIVE_DAYS or age >= OK_REFRESH_DAYS:
            return 2
        return None
    if mjd_now - discovery_mjd <= NO_ZTF_RECHECK_DAYS and age >= NO_ZTF_REFRESH_DAYS:
        return 3
    return None


def fetch_all_ztf(transients, mjd_now, prune=True):
    """The ZTF answer for every transient, from ALeRCE or from the cache.

    Returns ({name: (ztf_name, status, light curve)}, number failed). status
    is 'ok', 'no_ztf', 'error' (failed, nothing cached), or 'pending' (never
    asked, the time budget ran out first)."""
    cache = load_alerce_cache()
    queue = []
    for index, transient in transients.iterrows():
        priority = query_priority(cache.get(transient['name']), transient['discovery_mjd'], mjd_now)
        if priority is not None:
            queue.append((priority, index))
    # A stable sort, so within a priority the newest discovery goes first
    queue.sort(key=lambda item: item[0])
    tasks = [(transients.at[index, 'name'], transients.at[index, 'ra'], transients.at[index, 'dec'])
             for _, index in queue]
    kinds = {0: 'new', 1: 'failed last time', 2: 'with a light curve', 3: 'no ZTF object yet'}
    counts = {kinds[key]: value for key, value in pd.Series([p for p, _ in queue], dtype=int)
              .value_counts().sort_index().items()}
    print(f'{len(transients) - len(tasks)} of {len(transients)} transients answered from the cache. '
          f'Asking ALeRCE about {len(tasks)} {counts} with {ALERCE_THREADS} threads, '
          f'for at most {ALERCE_TIME_BUDGET:g} minutes ...')

    started = time.time()
    budget = 60.0 * ALERCE_TIME_BUDGET
    answers = {}
    chunk = 50
    with ThreadPoolExecutor(ALERCE_THREADS) as pool:
        for start in range(0, len(tasks), chunk):
            if time.time() - started > budget:
                print(f'  time budget reached after {start} of {len(tasks)}')
                break
            for result in pool.map(fetch_ztf, tasks[start:start + chunk]):
                answers[result[0]] = result[1:]
            if (start + chunk) % 500 == 0:
                print(f'  {start + chunk} of {len(tasks)}, {time.time() - started:.0f} s')
    failed = [task for task in tasks if task[0] in answers and answers[task[0]][1] == 'error']
    if failed and time.time() - started < budget:
        print(f'  asking again, one at a time, about the {len(failed)} that failed')
        for task in failed:
            if time.time() - started > budget:
                print('  time budget reached')
                break
            result = fetch_ztf(task)
            answers[result[0]] = result[1:]
    statuses = pd.Series([value[1] for value in answers.values()], dtype=object).value_counts().to_dict()
    print(f'  asked about {len(answers)} in {time.time() - started:.0f} s: {statuses}')

    results = {}
    n_stale = n_failed = n_pending = 0
    for name in transients['name']:
        entry = cache.get(name)
        cached_ok = entry is not None and entry['status'] != 'error'
        if name in answers and answers[name][1] != 'error':
            ztf_name, status, lightcurve = answers[name]
            cache[name] = dict(ztf_name=ztf_name, status=status, lightcurve=lightcurve, queried_mjd=mjd_now)
            results[name] = (ztf_name, status, lightcurve)
        elif cached_ok:
            # Not asked this run, or asked and failed: the last good answer
            if name in answers:
                n_stale += 1
            results[name] = (entry['ztf_name'], entry['status'], entry['lightcurve'])
        elif name in answers or entry is not None:
            # Failed this run, or failed last run and was not reached
            n_failed += 1
            message = answers[name][2] if name in answers else 'failed last run, not asked again'
            if entry is None or name in answers:
                cache[name] = dict(ztf_name=None, status='error', lightcurve=None, queried_mjd=mjd_now)
            results[name] = (None, 'error', message)
        else:
            n_pending += 1
            results[name] = (None, 'pending', None)
    save_alerce_cache(cache, transients['name'] if prune else list(cache))
    print(f'  {n_failed} failed with nothing cached, {n_stale} failed and use their cached answer, '
          f'{n_pending} not asked yet (the time budget ran out)\n')
    return results, n_failed


# ---------------------------------------------------------------------------
# Dust and catalogs
# ---------------------------------------------------------------------------

def sfd_ebv(ra_deg, dec_deg):
    """SFD E(B-V) at each position, from the dustmaps package like FLEET.
    The two map files are downloaded once, to DUSTMAP_DIR."""
    from dustmaps.config import config
    directory = pathlib.Path(DUSTMAP_DIR).expanduser()
    config['data_dir'] = str(directory)
    for pole in ('ngp', 'sgp'):
        target = directory / 'sfd' / f'SFD_dust_4096_{pole}.fits'
        # Each file is 67 MB, anything much smaller is a broken download
        if not target.exists() or target.stat().st_size < 1e6:
            import requests
            print(f'Downloading {target.name} to {target.parent} ...')
            target.parent.mkdir(parents=True, exist_ok=True)
            response = requests.get(SFD_URL + target.name, timeout=600)
            response.raise_for_status()
            partial = target.with_name(target.name + '.part')
            partial.write_bytes(response.content)
            partial.replace(target)
    import dustmaps.sfd
    from astropy.coordinates import SkyCoord
    return np.asarray(dustmaps.sfd.SFDQuery()(SkyCoord(np.asarray(ra_deg), np.asarray(dec_deg), unit='deg')),
                      dtype=float)


def cone_query(connection, table, ra_column, dec_column, columns, names, ra_deg, dec_deg):
    """Every row of a table within SEARCH_RADIUS of each position. Returns a
    table with a 'name' column and the columns renamed to FLEET's names."""
    select = ', '.join(f'c."{column}" AS "{fleet_name}"' for fleet_name, column in columns.items())
    parts = []
    for start in range(0, len(names), DB_BATCH):
        batch = slice(start, start + DB_BATCH)
        rows = list(zip(names[batch], ra_deg[batch], dec_deg[batch]))
        values = ', '.join(['(%s::text, %s::float8, %s::float8)'] * len(rows))
        query = (f'SELECT t.name AS name, {select} FROM (VALUES {values}) AS t(name, ra, dec) '
                 f'JOIN {table} c ON q3c_join(t.ra, t.dec, c."{ra_column}", c."{dec_column}", {SEARCH_RADIUS / 3600.0})')
        parameters = [value for row in rows for value in (str(row[0]), float(row[1]), float(row[2]))]
        with connection.cursor() as cursor:
            cursor.execute(query, parameters)
            header = [description[0] for description in cursor.description]
            parts.append(pd.DataFrame(cursor.fetchall(), columns=header))
    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['name'] + list(columns))
    # Missing values are -999 in PS1 and -9999 in SDSS
    for column in result.columns:
        if column != 'name' and not column.startswith('objID'):
            values = pd.to_numeric(result[column], errors='coerce').astype(float)
            result[column] = values.where((values > -900) & (values < 9000))
    return result


def query_catalogs(transients):
    """The merged PS1 + SDSS catalog around every transient, {name: table}."""
    import psycopg
    names = transients['name'].to_numpy()
    ra_deg, dec_deg = transients['ra'].to_numpy(float), transients['dec'].to_numpy(float)
    print(f'Querying {DB_NAME} for the sources within {SEARCH_RADIUS:g}" of {len(names)} transients ...')
    started = time.time()
    with psycopg.connect(host=DB_HOST, dbname=DB_NAME, user=DB_USER) as connection:
        ps1 = cone_query(connection, PS1_TABLE, PS1_RA, PS1_DEC, PS1_COLUMNS, names, ra_deg, dec_deg)
        print(f'  {len(ps1)} PS1 rows, {time.time() - started:.0f} s')
        sdss = cone_query(connection, SDSS_TABLE, SDSS_RA, SDSS_DEC, SDSS_COLUMNS, names, ra_deg, dec_deg)
        print(f'  {len(sdss)} SDSS rows, {time.time() - started:.0f} s')
        if USE_STAR_FILTER and len(ps1):
            objids = [int(objid) for objid in ps1['objID_3pi'].dropna().unique()]
            scores = []
            with connection.cursor() as cursor:
                for start in range(0, len(objids), 5000):
                    cursor.execute(f'SELECT {PSC_OBJID}, {PSC_SCORE} FROM {PSC_TABLE} WHERE {PSC_OBJID} = ANY(%s)',
                                   [objids[start:start + 5000]])
                    scores += cursor.fetchall()
            scores = {int(objid): float(score) for objid, score in scores}
            ps1['ps_score_3pi'] = ps1['objID_3pi'].map(lambda objid: scores.get(int(objid), np.nan))
            print(f'  {len(scores)} PS1 point-source scores, {time.time() - started:.0f} s')

    # As in FLEET, drop duplicated objects and PS1 rows without any PSF magnitude
    ps1 = ps1.drop_duplicates(['name', 'objID_3pi'])
    ps1 = ps1[ps1[['gPSFMag_3pi', 'rPSFMag_3pi', 'iPSFMag_3pi']].notna().any(axis=1)]
    sdss = sdss.drop_duplicates(['name', 'objID_sdss'])
    sdss = sdss[sdss[['psfMag_g_sdss', 'psfMag_r_sdss', 'psfMag_i_sdss']].notna().any(axis=1)]
    ps1_groups = {name: rows.drop(columns='name') for name, rows in ps1.groupby('name', sort=False)}
    sdss_groups = {name: rows.drop(columns='name') for name, rows in sdss.groupby('name', sort=False)}
    empty_ps1 = ps1.iloc[:0].drop(columns='name')
    empty_sdss = sdss.iloc[:0].drop(columns='name')
    catalogs = {}
    for name in names:
        catalogs[name] = merge_ps1_sdss(ps1_groups.get(name, empty_ps1), sdss_groups.get(name, empty_sdss))
    return catalogs


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def evaluate(transients, ztf, catalogs, ebv, mjd_now):
    """One row per transient with everything the selection uses."""
    rows = []
    for index, transient in transients.iterrows():
        name = transient['name']
        row = dict(name=name, type=transient['type'], ra=transient['ra'], dec=transient['dec'],
                   discovery_mjd=transient['discovery_mjd'], reporting_group=transient['reporting_group'],
                   ebv=ebv[index])
        ztf_name, status, lightcurve = ztf[name]
        row.update(ztf_name=ztf_name or '', ztf_status=status, source='')

        metrics = None
        if status == 'ok':
            lightcurve = lightcurve.copy()
            correction = lightcurve['Filter'].map({'g': EXTINCTION['ztf_g'], 'r': EXTINCTION['ztf_r']}) * ebv[index]
            lightcurve['Mag'] = lightcurve['Raw'] - correction
            metrics = lightcurve_metrics(lightcurve)
        if metrics is not None:
            row.update(metrics, source='ztf')
        elif USE_TNS_FALLBACK and status not in ('error', 'pending') and np.isfinite(transient['discovery_mag']):
            # No ZTF light curve: the discovery magnitude stands in for the peak
            band = 'g' if transient['filter'] in G_LIKE_FILTERS else 'r'
            row.update({f'peak_{band}': transient['discovery_mag'] - EXTINCTION[f'ztf_{band}'] * ebv[index],
                        f'bright_raw_{band}': transient['discovery_mag'],
                        'last_mjd': transient['discovery_mjd'], 'source': 'tns'})
            row['tns_mag'], row['tns_filter'] = transient['discovery_mag'], transient['filter']

        if INCLUDE_GALAXIES and name in catalogs:
            row.update(host_association(catalogs[name], transient['ra'], transient['dec'], ebv[index]))
        rows.append(row)
    table = pd.DataFrame(rows)
    # Without host galaxies these stay empty, so Pcc and Dm are nan
    for column in ('n_sources', 'host_Pcc', 'host_g', 'host_r', 'host_g_raw', 'host_r_raw',
                   'near_sep', 'near_ps_score'):
        if column not in table:
            table[column] = np.nan
    for column in ('peak_g', 'peak_r', 'rise_days', 'last_mjd', 'bright_raw_g', 'bright_raw_r', 'n_det',
                   'last_mag_g', 'last_err_g', 'last_mjd_g', 'last_mag_r', 'last_err_r', 'last_mjd_r',
                   'tns_mag', 'tns_filter'):
        if column not in table:
            table[column] = np.nan

    table['dm'] = np.fmax(table['host_g'] - table['peak_g'], table['host_r'] - table['peak_r'])
    has_peak = table['peak_g'].notna() | table['peak_r'].notna()
    if INCLUDE_GALAXIES:
        covered = table['n_sources'] > 0
        nominal = has_peak & covered & ((table['dm'] >= DM_THRESHOLD) | (table['host_Pcc'] > PCC_THRESHOLD))
    else:
        # No host cuts: everything with photometry passes
        covered = pd.Series(True, index=table.index)
        nominal = has_peak
    star = (table['near_sep'] < STAR_RADIUS) & (table['near_ps_score'] >= PS_SCORE_MIN)
    age = mjd_now - table['last_mjd']
    active = np.where(table['source'] == 'ztf', age <= RECENT_DETECTION_DAYS, age <= FALLBACK_ACTIVE_DAYS)
    table['nominal'] = nominal
    table['underguide'] = nominal & (table['rise_days'] >= RISE_THRESHOLD)
    table['star'] = star
    table['active'] = active
    table['selected'] = nominal & active & ~(star & USE_STAR_FILTER)

    reason = np.full(len(table), 'selected', dtype=object)
    reason[(star & USE_STAR_FILTER).to_numpy()] = 'star'
    reason[~np.asarray(active, dtype=bool)] = 'not detected recently'
    reason[~nominal.to_numpy()] = 'fails the cuts'
    reason[~covered.to_numpy()] = 'no catalog coverage'
    reason[~has_peak.to_numpy()] = 'no photometry'
    reason[(table['ztf_status'] == 'error').to_numpy()] = 'ALeRCE query failed'
    reason[(table['ztf_status'] == 'pending').to_numpy()] = 'not asked ALeRCE yet (cache still filling)'
    table['reason'] = reason

    # Merit: the tier, minus a little so that no two are equal. Within a tier
    # the longest rise goes first (the best single discriminant in the note),
    # then the most recent discovery. Not Dm: the largest Dm are mostly CVs
    # and novae
    tier = np.where(table['source'] == 'tns', MERIT_FALLBACK,
                    np.where(table['underguide'], MERIT_UNDERGUIDE, MERIT_NOMINAL))
    table['merit'] = np.nan
    selected = table['selected'].to_numpy()
    rise = table['rise_days'].fillna(-1.0).to_numpy(dtype=float)
    discovery = table['discovery_mjd'].to_numpy(dtype=float)
    for value in np.unique(tier[selected]):
        rows = np.where(selected & (tier == value))[0]
        order = np.lexsort((-discovery[rows], -rise[rows]))
        steps = np.arange(len(rows)) / max(len(rows) - 1, 1)
        table.loc[table.index[rows[order]], 'merit'] = np.round(value - MERIT_SPREAD * steps, 4)

    # Brightness class from the total light: brightest detection plus the host
    total = np.fmin(combine_magnitudes(table['bright_raw_g'], table['host_g_raw']),
                    combine_magnitudes(table['bright_raw_r'], table['host_r_raw']))
    table['total_mag'] = total
    table['opt_brightness'] = np.where(total < BRIGHT_LIMIT, 'B', np.where(total < FAINT_LIMIT, 'I', 'F'))
    return table


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_outputs(table, folder, timestamp, mjd_now, time_started, log_name):
    """The targets, meta and details files of this run."""
    selected = table[table['selected']].sort_values('merit', ascending=False)
    targets = pd.DataFrame(dict(
        sel_objid=selected['name'],
        ra=selected['ra'].astype('float64'),
        dec=selected['dec'].astype('float64'),
        merit=selected['merit'].astype('float32'),
        cadence=CADENCE,
        n_exposures=np.int32(N_EXPOSURES),
        dark_only=DARK_ONLY,
        opt_brightness=selected['opt_brightness'],
        ir_brightness=IR_BRIGHTNESS,
        fiber_type=FIBER_TYPE,
        observe_from=np.round(mjd_now, 3),
        observe_until=np.round(mjd_now + OBSERVE_WINDOW_DAYS, 3),
        sel_mag_ztf_g=selected['last_mag_g'], sel_mag_err_ztf_g=selected['last_err_g'],
        sel_mag_mjd_ztf_g=selected['last_mjd_g'],
        sel_mag_ztf_r=selected['last_mag_r'], sel_mag_err_ztf_r=selected['last_err_r'],
        sel_mag_mjd_ztf_r=selected['last_mjd_r'],
        sel_mag_tns=selected['tns_mag'], sel_mag_mjd_tns=np.where(selected['tns_mag'].notna(),
                                                                   selected['discovery_mjd'], np.nan),
    ))
    targets_name = f'{SELECTOR}_{timestamp}_targets.csv'
    targets.to_csv(folder / targets_name, index=False, float_format='%.6f')

    details_name = f'{SELECTOR}_{timestamp}_details.csv'
    table.to_csv(folder / details_name, index=False)

    import yaml
    base = f'{OUTPUT_BASE}/{timestamp}'
    meta = {'selector_run': {
        'selector': SELECTOR,
        'repo': REPO_URL,
        'tag': CODE_TAG,
        'time_started': time_started.isoformat(timespec='seconds'),
        'time_datafile': datetime.datetime.now(UTAH).isoformat(timespec='seconds'),
        'chpc_username': CHPC_USERNAME,
        'mode': MODE,
        'datafile': f'{base}/{targets_name}',
        'cmd': os.path.basename(__file__),
        'logfile': f'{base}/{log_name}',
        'bandpasses': {
            'ztf_g': {'system': 'AB', 'mag_type': 'difference image psf', 'lambda_eff': 474.6, 'err_metric': '1sigma'},
            'ztf_r': {'system': 'AB', 'mag_type': 'difference image psf', 'lambda_eff': 636.6, 'err_metric': '1sigma'},
            'tns': {'system': 'AB', 'mag_type': 'TNS discovery magnitude, any filter'},
        },
        # Not part of the format, kept for the record
        'n_targets': int(len(targets)),
        'n_underguide': int(selected['underguide'].sum()),
        'n_without_ztf': int((selected['source'] == 'tns').sum()),
        'n_examined': int(len(table)),
        'details': f'{base}/{details_name}',
        'cuts': {'include_galaxies': INCLUDE_GALAXIES, 'pcc_threshold': PCC_THRESHOLD, 'dm_threshold': DM_THRESHOLD, 'rise_threshold': RISE_THRESHOLD,
                 'star_filter': USE_STAR_FILTER, 'discovery_window_days': DISCOVERY_WINDOW_DAYS,
                 'recent_detection_days': RECENT_DETECTION_DAYS, 'tns_fallback': USE_TNS_FALLBACK,
                 'drop_classified': DROP_CLASSIFIED},
    }}
    with open(folder / f'{SELECTOR}_{timestamp}_meta.yaml', 'w') as meta_file:
        yaml.safe_dump(meta, meta_file, sort_keys=False)
    return targets


# ---------------------------------------------------------------------------

def main():
    time_started = datetime.datetime.now(UTAH)
    mjd_now = now_mjd()
    timestamp = f'{mjd_now:.{TIMESTAMP_DECIMALS}f}' if TIMESTAMP_DECIMALS else str(int(mjd_now))
    root = os.environ.get('DUE_ROOT', DUE_ROOT)
    folder = pathlib.Path(OUTPUT_BASE.replace('${DUE_ROOT}', root)) / timestamp
    folder.mkdir(parents=True, exist_ok=True)
    log_name = f'{SELECTOR}_{timestamp}.log'
    log_file = open(folder / log_name, 'w')
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)
    print(f'{SELECTOR} {CODE_TAG}, started {time_started.isoformat(timespec="seconds")}, MJD {mjd_now:.3f}')
    print(f'Writing to {folder}\n')

    transients = select_recent(tns_list(mjd_now), mjd_now)
    if MAX_OBJECTS:
        transients = transients.iloc[:MAX_OBJECTS].reset_index(drop=True)
    print(f'{len(transients)} transients discovered in the last {DISCOVERY_WINDOW_DAYS} days, Dec > {DEC_MIN:g}, '
          f'{"unclassified only" if DROP_CLASSIFIED else "classified or not"}\n')
    if len(transients) == 0:
        sys.exit('No transients to look at, which should never happen. Nothing written.')

    ztf, n_failed = fetch_all_ztf(transients, mjd_now, prune=not MAX_OBJECTS)
    failed = n_failed / len(transients)
    if failed > MAX_FAILED_FRACTION:
        sys.exit(f'{100 * failed:.0f}% of the ALeRCE queries failed. Nothing written, the previous list stays active.')

    ebv = sfd_ebv(transients['ra'], transients['dec'])
    catalogs = {}
    if INCLUDE_GALAXIES:
        try:
            # Only transients that can be selected: a ZTF light curve, or the
            # TNS discovery magnitude if USE_TNS_FALLBACK is True
            usable = [ztf[name][1] == 'ok' or (USE_TNS_FALLBACK and ztf[name][1] not in ('error', 'pending'))
                      for name in transients['name']]
            catalogs = query_catalogs(transients[usable])
        except Exception:
            traceback.print_exc()
            sys.exit('The database query failed. Nothing written, the previous list stays active.')
    else:
        print('INCLUDE_GALAXIES is False: no host galaxies, no Pcc or Dm cut. Every transient with '
              'photometry that was detected recently is selected\n')

    table = evaluate(transients, ztf, catalogs, ebv, mjd_now)
    targets = write_outputs(table, folder, timestamp, mjd_now, time_started, log_name)

    print(f'\n{len(table)} transients examined:')
    for reason, count in table['reason'].value_counts().items():
        print(f'  {count:6d}  {reason}')
    selected = table[table['selected']]
    print(f'\n{len(targets)} targets: {int(selected["underguide"].sum())} under-guide, '
          f'{int((~selected["underguide"] & (selected["source"] == "ztf")).sum())} nominal, '
          f'{int((selected["source"] == "tns").sum())} without a ZTF light curve')
    print(f'Brightness classes: {selected["opt_brightness"].value_counts().to_dict()}')
    print(f'Finished in {(now_mjd() - mjd_now) * 1440:.1f} minutes')


if __name__ == '__main__':
    main()
