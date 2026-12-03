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
Check that everything trig_slsne_cand_tns_ps1_north.py needs works on Utah, without
writing any target list. Run it once from a notchpeak shell before the first
Selector run, and again whenever something changes:

    module load uv/sdss
    ./test_utah_setup.py

It checks, and prints OK or PROBLEM for each:

    1. The output folder can be written to
    2. TNS, ALeRCE and GitHub can be reached
    3. sdss6db accepts the connection (password from ~/.pgpass)
    4. The three catalog tables have the columns the Selector asks for, and
       prints the real column names and indexes if they do not
    5. A 1 arcmin cone search works, and how long it takes
    6. Where the PS1 table has sources: a few Galactic latitudes and
       declinations, to see the |b| and Dec limits of what was loaded
    7. The whole host query for TEST_POSITIONS, timed

Nothing is passed on the command line, the settings are below. The table and
column names are read from trig_slsne_cand_tns_ps1_north.py, which must be in the
same folder.
"""

import os
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trig_slsne_cand_tns_ps1_north as selector

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Name, RA, Dec of a few real transients to test the cone search on
TEST_POSITIONS = [('2019stc', 103.5962619, 17.4920422),
                  ('2018jbr', 201.5396836, 26.4765089),
                  ('2019neq', 268.611401588, 47.261284416)]

# Galactic latitudes probed at l = PROBE_L, and declinations probed at
# RA = PROBE_RA, with a cone of PROBE_RADIUS arcsec
PROBE_L = 60.0
PROBE_B = [0, 2, 5, 8, 10, 12, 15, 20, 30, -5, -10, -15, -20]
PROBE_RA = 180.0
PROBE_DEC = [-35, -31, -29, -25, 0, 30, 60, 85]
PROBE_RADIUS = 120.0

# ---------------------------------------------------------------------------

problems = []


def report(ok, text):
    print(f'  {"OK     " if ok else "PROBLEM"}  {text}')
    if not ok:
        problems.append(text)


def galactic_to_equatorial(l_deg, b_deg):
    from astropy.coordinates import SkyCoord
    coordinate = SkyCoord(l=l_deg, b=b_deg, unit='deg', frame='galactic').icrs
    return float(coordinate.ra.deg), float(coordinate.dec.deg)


def check_folder():
    print('\n1. Output folder')
    root = os.environ.get('DUE_ROOT', selector.DUE_ROOT)
    print(f'  DUE_ROOT environment variable: {os.environ.get("DUE_ROOT", "not set, using the setting")}')
    folder = pathlib.Path(selector.OUTPUT_BASE.replace('${DUE_ROOT}', root))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        test_file = folder / 'write_test.tmp'
        test_file.write_text('test')
        test_file.unlink()
        report(True, f'can write to {folder}')
    except Exception as problem:
        report(False, f'cannot write to {folder}: {problem}. Ask Tom for the access ACL on selectors/{selector.CHPC_USERNAME}')


def check_network():
    print('\n2. Network')
    import requests
    # ALeRCE is checked just below, by asking for a real light curve
    for label, url in (('TNS', 'https://www.wis-tns.org'), ('GitHub', selector.CLASSIFICATION_URL)):
        try:
            response = requests.get(url, timeout=60, stream=True, headers={'User-Agent': 'Mozilla/5.0'})
            # Any answer from TNS means it can be reached, the GitHub file has to be there
            reached = response.status_code == 200 if label == 'GitHub' else response.status_code < 500
            report(reached, f'{label} answered with status {response.status_code}')
        except Exception as problem:
            report(False, f'{label} cannot be reached: {type(problem).__name__}')
    try:
        name, ztf_name, status, lightcurve = selector.fetch_ztf(TEST_POSITIONS[0])
        rows = len(lightcurve) if status == 'ok' else 0
        report(status == 'ok', f'ALeRCE light curve of {name}: {status}, {ztf_name}, {rows} rows')
    except Exception as problem:
        report(False, f'ALeRCE light curve query failed: {problem}')
    try:
        ebv = selector.sfd_ebv([TEST_POSITIONS[0][1]], [TEST_POSITIONS[0][2]])
        report(np.isfinite(ebv[0]), f'SFD dust maps in {selector.DUSTMAP_DIR}, E(B-V) = {ebv[0]:.4f} at {TEST_POSITIONS[0][0]}')
    except Exception as problem:
        report(False, f'SFD dust maps: {problem}')
    if selector.INCLUDE_GALAXIES:
        reference = pathlib.Path(selector.HERE) / selector.CLASSIFICATION_FILE
        report(reference.exists(), f'{selector.CLASSIFICATION_FILE} next to the Selector (downloaded on the first run if not)')


def table_columns(cursor, table):
    schema, name = table.split('.')
    cursor.execute('SELECT column_name, data_type FROM information_schema.columns '
                   'WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position', [schema, name])
    return cursor.fetchall()


def check_table(cursor, table, columns):
    schema, name = table.split('.')
    found = table_columns(cursor, table)
    if not found:
        report(False, f'{table} does not exist or cannot be read')
        return
    names = [row[0] for row in found]
    missing = [column for column in columns if column not in names]
    report(not missing, f'{table} has the {len(columns)} columns the Selector asks for'
           if not missing else f'{table} is missing {missing}')
    if missing:
        print(f'           its columns are: {", ".join(f"{n} ({t})" for n, t in found)}')
    cursor.execute('SELECT reltuples::bigint FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
                   'WHERE n.nspname = %s AND c.relname = %s', [schema, name])
    rows = cursor.fetchone()
    cursor.execute('SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s', [schema, name])
    indexes = [row[0] for row in cursor.fetchall()]
    print(f'           about {rows[0]:,} rows, {len(indexes)} indexes')
    for index in indexes:
        print(f'             {index.split(" USING ")[-1]}')
    has_q3c = any('q3c' in index.lower() for index in indexes)
    return has_q3c


def check_database():
    print('\n3. sdss6db')
    import psycopg
    pgpass = pathlib.Path('~/.pgpass').expanduser()
    if not pgpass.exists() and not os.environ.get('PGPASSWORD'):
        report(False, f'no ~/.pgpass. Create it with one line, {selector.DB_HOST}:*:{selector.DB_NAME}:{selector.DB_USER}:<password>, '
                      'then chmod 600 ~/.pgpass')
        return
    try:
        connection = psycopg.connect(host=selector.DB_HOST, dbname=selector.DB_NAME, user=selector.DB_USER,
                                     connect_timeout=30)
    except Exception as problem:
        report(False, f'cannot connect: {str(problem).strip()[:200]}')
        return
    report(True, f'connected to {selector.DB_NAME} on {selector.DB_HOST} as {selector.DB_USER}')

    with connection, connection.cursor() as cursor:
        cursor.execute("SELECT extname FROM pg_extension WHERE extname = 'q3c'")
        report(cursor.fetchone() is not None, 'the q3c extension is installed')

        print('\n4. Tables')
        q3c = check_table(cursor, selector.PS1_TABLE, list(selector.PS1_COLUMNS.values()))
        report(bool(q3c), f'{selector.PS1_TABLE} has a q3c index (without one the cone search is too slow)')
        q3c = check_table(cursor, selector.SDSS_TABLE, list(selector.SDSS_COLUMNS.values()))
        report(bool(q3c), f'{selector.SDSS_TABLE} has a q3c index')
        check_table(cursor, selector.PSC_TABLE, [selector.PSC_OBJID, selector.PSC_SCORE])

        print('\n5. Cone search')
        for table, ra_column, dec_column in ((selector.PS1_TABLE, selector.PS1_RA, selector.PS1_DEC),
                                             (selector.SDSS_TABLE, selector.SDSS_RA, selector.SDSS_DEC)):
            for name, ra_deg, dec_deg in TEST_POSITIONS:
                started = time.time()
                try:
                    cursor.execute(f'SELECT count(*) FROM {table} WHERE q3c_radial_query("{ra_column}", "{dec_column}", '
                                   f'%s, %s, %s)', [ra_deg, dec_deg, selector.SEARCH_RADIUS / 3600.0])
                    count = cursor.fetchone()[0]
                    seconds = time.time() - started
                    report(seconds < 10, f'{table} around {name}: {count} sources in {seconds:.2f} s')
                except Exception as problem:
                    connection.rollback()
                    report(False, f'{table} around {name}: {str(problem).strip()[:150]}')

        print('\n6. Where the PS1 table has sources')
        print(f'  Galactic latitude, at l = {PROBE_L:g} (sources within {PROBE_RADIUS:g}")')
        for b_deg in PROBE_B:
            ra_deg, dec_deg = galactic_to_equatorial(PROBE_L, b_deg)
            cursor.execute(f'SELECT count(*) FROM {selector.PS1_TABLE} WHERE q3c_radial_query("{selector.PS1_RA}", '
                           f'"{selector.PS1_DEC}", %s, %s, %s)', [ra_deg, dec_deg, PROBE_RADIUS / 3600.0])
            print(f'    b = {b_deg:+4d}: {cursor.fetchone()[0]:6d}')
        print(f'  Declination, at RA = {PROBE_RA:g}')
        for dec_deg in PROBE_DEC:
            cursor.execute(f'SELECT count(*) FROM {selector.PS1_TABLE} WHERE q3c_radial_query("{selector.PS1_RA}", '
                           f'"{selector.PS1_DEC}", %s, %s, %s)', [PROBE_RA, dec_deg, PROBE_RADIUS / 3600.0])
            print(f'    Dec = {dec_deg:+4d}: {cursor.fetchone()[0]:6d}')
        print('  If the counts drop to zero below some |b|, set GAL_B_MIN in the Selector to that value.')

    print('\n7. The Selector\'s own host query')
    import pandas as pd
    transients = pd.DataFrame(TEST_POSITIONS, columns=['name', 'ra', 'dec'])
    try:
        started = time.time()
        catalogs = selector.query_catalogs(transients)
        seconds = time.time() - started
        ebv = selector.sfd_ebv(transients['ra'], transients['dec'])
        for index, (name, ra_deg, dec_deg) in enumerate(TEST_POSITIONS):
            host = selector.host_association(catalogs[name], ra_deg, dec_deg, ebv[index])
            report(host['n_sources'] > 0, f'{name}: {host["n_sources"]} sources, Pcc = {host["host_Pcc"]:.4g}, '
                   f'host g = {host["host_g"]:.2f}, r = {host["host_r"]:.2f}, {host["host_separation"]:.2f}" away')
        print(f'  {seconds:.1f} s for {len(transients)} transients')
        print('  For comparison, the "db" run of validate_selector.py on the cached catalogs gives, Pcc / g / r:')
        print('    2019stc 0.0061 / 21.68 / 21.35    2018jbr 0.0021 / 15.44 / 15.26    2019neq 0.0042 / 19.68 / 19.58')
    except Exception as problem:
        report(False, f'host query failed: {str(problem).strip()[:300]}')


def main():
    check_folder()
    check_network()
    if selector.INCLUDE_GALAXIES:
        check_database()
    else:
        print('\n3. sdss6db: skipped, INCLUDE_GALAXIES is False in the Selector')
    print('\n' + ('Everything works.' if not problems else f'{len(problems)} problem(s):'))
    for problem in problems:
        print(f'  - {problem}')


if __name__ == '__main__':
    main()
