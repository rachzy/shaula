# TESS hunt selection, 2026-12-27

MIT lists cover 603,810 TIC IDs.

| Rule | Stars remaining |
|---|---:|
| At least 5 sectors | 88,731 |
| Dwarf | 61,800 |
| log g >= 4.1 | 40,734 |
| Radius <= 1.1 | 27,142 |
| Tmag <= 12 | 16,002 |
| Contamination <= 0.1 | 13,014 |
| Position available | 13,014 |
| No listed ID | 12,150 |
| No VSX binary within 42 arcsec | 12,069 |
| No VSX variable within 2 arcsec | 9,539 |
| No listed signal within 42 arcsec | 9,538 |
| No blocked aliases | 9,538 |
| No blocked star within 21 arcsec | 9,538 |

Selected 300 without replacement with seed 20261227.
The input pool is sorted by TIC ID before sampling. The first 30
positions have a seeded shuffle of 20 clear and 10 weak injections.

No overnight relaxation was needed. Each draw position represents one distinct TIC.
The 300 targets have 3,736 two-minute sector listings, with a median of 8 per star
and a range of 5 to 40. The first ten have 164 listings. These counts measure
requested coverage. Usable coverage is determined only after cleaning.

## Catalogue coverage

All inputs were fetched on 2026-12-27 UTC. The dated snapshots in `catalogues/`,
the full `pool.csv`, cones and Lesath cache stay local.

- [MIT two-minute lists](https://tess.mit.edu/public/target_lists/target_lists.html)
  cover sectors 1–113 with none missing. Only all-target two-minute CSVs were
  used, with IDs counted once per sector.
- [MAST TIC](https://mast.stsci.edu/api/v0/invoke) returned all 90,969 distinct
  requested IDs across the five-sector and blocked lists.
- The [Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/TAP/)
  returned 8,183 TOIs with all dispositions and 6,488 composite planet records.
  [ExoFOP](https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv)
  returned 5,139 CTOIs. The [TESS EB catalogue](https://tessebs.villanova.edu/search)
  returned 4,584 in-catalogue rows on 4,578 TICs.
- All 13,014 stars passing the physical cuts were checked in grouped 130 arcsec
  cones against [Gaia DR3 eclipsing binaries](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=I/358/veb)
  and [VSX](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=B/vsx/vsx)
  through the Harvard VizieR mirror. The extra radius supports the later two-arcminute
  binary check. Every query included a control position at the end, removed before
  matching. There were 862 distinct Gaia binaries and 7,810 distinct VSX entries.
- All 134 CSVs linked from [MAST TCE bulk downloads](https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html)
  were retrieved after retries, with 343,215 rows across single and combined searches.
  Single-sector files extend through sector 109. Treat gaps in coverage as unchecked.
  TCEs do not affect selection.

## Positions and exclusions

The blocked list combines 992 existing holdout entries and 2,578 distinct training
identifiers across Fang models `20261223T012708Z-a4e58491`, `20261225T091323Z-fb39d784`
and `20261226T060244Z-52922af2`. The guard expands linked TIC, KIC and EPIC IDs.
The sky check covers 3,445 TICs plus KIC 9896438, whose position and motion came
from the original Kepler Input Catalog (VizieR V/133/kic). Two TIC artifacts without
cross-IDs were checked by exact ID and position.

TIC positions use RA_orig and Dec_orig, with J2000 plus 15.5 years of proper motion
as a fallback. The archive and CTOI positions agree with original TIC coordinates.
TESS EB positions were advanced from J2000 where motions were present. For the
29 missing motions, an independent TIC lookup found a maximum offset of 0.054
arcsec and the closest such binary was 335.6 arcsec from the pool.
Gaia DR3 positions were moved back
half a year with ESA proper motions. One Gaia binary lacked motion and was
109.5 arcsec from its query centre. VSX has J2000 coordinates, so both sides
of the VSX check use J2000. The same-star tolerance for VSX is 2 arcsec.
Eclipsing types including mixed classifications also use the 42 arcsec exclusion.

A separate Cartesian sky-distance check reproduced the entire eligible pool.
None of the 12 controls is in the draw. No light curves were used in selection.

## Reservation and offline checks

All 300 neighbour cones and all 300 Lesath TIC entries (revision 9b4393a)
were checked against the target ID, coordinates and brightness in the TIC.
The holdout guard originally warned that all 300 new IDs were missing from
its crosswalk. Shaula's cross-ID audit on just the new stars found KIC 8006792
for TIC 123317643 and EPIC 251384914 for TIC 386883908. Neither matched
an existing entry. The reservation includes the crosswalk rows so the guard
blocks the two aliases as well.
