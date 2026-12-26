# Engine parity

This page compares results of the C engine with three references:

| Reference | What it checks |
| --- | --- |
| [Legacy backend](#engine-and-legacy-backend) | the Cython extension of this repository, run now on the same case files |
| [Results of `main`](#engine-and-main) | results committed on the former branch `main` (`9409b62`, tag `former-main`), for cases the legacy backend cannot serve |
| [Stored engine results](#engine-and-its-stored-results) | results of the engine of November 2026 (`5acb382`, layout 4x8), for the same documents |

On this page `main` always means that former branch, a Python solver that this package
has replaced.

The engine of the tables is `cac4fba`. The five limit loads have other settings since and
were measured again with `99a7371`. The commit of the submodule, `da38bab`, has the sources
of `99a7371`; only its changelog differs. The other engine commits named on this page belong
to the development history of the engine, which is not on GitHub. For the limit loads see
[Limit-load factors](#limit-load-factors). All other cases resolve to the same runs
as before the move, so they were not solved again. All numbers are in
[tests/parity/record.json](../tests/parity/record.json); the tables are generated
from it. Cases missing in a table are listed with the reason under
[Cases not compared](#cases-not-compared).

**Summary**

- Where both solve the same problem, the engine and the legacy backend agree
  to 5e-6 in the factor in 2D and to 2e-3…6e-3 in 3D. The 3D difference comes from the
  quadrature of P2 elements; with equal quadrature it falls below 2e-5.
- Against `main` the factor differs by up to 4.3e-2 (CASE-020), again from the
  quadrature. CASE-001 is [open](#open-differences).
- The engine repeats its stored results within 1e-8, except in CASE-001 and CASE-021.
- The five limit loads have new reference factors, with tighter tolerances and another
  end of the path. Only CASE-002 and CASE-004 give a limit factor. CASE-008, CASE-014 and
  CASE-020 give the factor at a prescribed work; see
  [Limit-load factors](#limit-load-factors).
- Two runs with the same layout are now identical in every bit. The repetition within
  1e-8 holds for an equal number of MPI ranks. With another number the factor
  changes more, up to 6e-4 in a limit load with the old settings, because the linear
  systems are solved to a tolerance of 1e-2; see
  [Engine with other rank counts](#engine-with-other-rank-counts).
- The comparison found four errors of the **legacy** backend: limit-load cases are
  solved as strength reduction, conductivities are ignored, one seepage case does not
  converge, and CASE-010 has additional supports.

## How the numbers are made

- **Factor, last state.** Both runs end at the same work (`--omega-max`), so nothing
  is interpolated. Stored results of `main` end elsewhere; there the longer curve is
  interpolated linearly in the work at the last common work.
- **Factor, along the curve.** The largest difference at the accepted states of both
  runs in the common work range. Between its states a curve is interpolated linearly in
  the work. `interpolation` in the record is the change when a monotone cubic is used
  instead.
- **Displacement, pore pressure.** Euclidean norm of the difference of the nodal
  values, divided by that of the reference. Engine values are first put in the node
  order of the case mesh.
- **Sorted values, largest displacement.** Used where the nodes of a stored result of
  `main` are permuted and the file has no coordinates.
- **Every state.** The largest difference over all accepted states of two engine runs.
  If the runs accepted different states, their curves and last states are compared. The
  unloaded state of a limit load must have no displacement and is not compared.

All differences are relative. A limit is set after the measurement, at most ten times
the difference. "Open" means that the cause has not been shown; such a row has no
limit. A run with a step limit is marked as a smoke run; all others have full length.

## Engine and legacy backend

The legacy backend ran with 8 MPI ranks.

<!-- table: legacy -->
| Case | Order | Layout | Quantity | Difference | Limit | Cause |
| --- | --- | --- | --- | --- | --- | --- |
| `2d-homogeneous-ssr` (CASE-003) | P2 | 4x2 | displacement, last state | 1.2e-4 | 2e-4 | [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 4.4e-3 | 1e-2 | [interpolation-between-states](#interpolation-between-states), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 4.9e-6 | 1e-5 | [newton-tolerance](#newton-tolerance) |
| `3d-heterogeneous-seepage` (CASE-009) | P2 | 4x2 | pore pressure | 9.1e-3 | 2e-2 | [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d) |
| `3d-heterogeneous-ssr-p2` (CASE-011) | P2 | 4x2 | displacement, last state | 1.4e-2 | 5e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 7.2e-2 | 2e-1 | [interpolation-between-states](#interpolation-between-states), [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 2.1e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
| `3d-homogeneous-ssr-p2` (CASE-017) | P2 | 4x2 | displacement, last state | 1.2e-2 | 2e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 2.7e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 2.7e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
| `3d-homogeneous-ssr-p2-legacy-rollers` (CASE-018) | P2 | 4x2 | displacement, last state | 1.2e-2 | 2e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 2.6e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 2.6e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
| `3d-siopt-ssr` (CASE-021) | P2 | 4x2 | displacement, last state | 2.6e-2 | 5e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 5.7e-3 | 1e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 5.7e-3 | 1e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
<!-- end of table: legacy -->

## Engine and `main`

`main` leaves the base of the homogeneous and heterogeneous 3D slopes free to slide;
the case files of this repository hold it. Only 3D cases with equal supports are listed.

<!-- table: main -->
| Case | Order | Layout | Quantity | Difference | Limit | Cause |
| --- | --- | --- | --- | --- | --- | --- |
| `2d-franz-dam-ssr` (CASE-001) | P2 | 4x1 | displacement, last state | 8.4e-2 | open | not known |
|  |  |  | factor, along the curve | 1.1e-3 | open | not known |
|  |  |  | factor, last state | 1.1e-3 | open | not known |
|  |  |  | pore pressure | 1.9e-8 | 5e-8 | [seepage-tolerance](#seepage-tolerance) |
| `2d-homogeneous-ll` (CASE-002) | P2 | 4x2 | factor, along the curve | 2.5e-3 | 5e-3 | [interpolation-between-states](#interpolation-between-states), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 3.5e-4 | 1e-3 | [newton-tolerance](#newton-tolerance) |
| `2d-homogeneous-ssr` (CASE-003) | P2 | 4x2 | factor, along the curve | 2.4e-5 | 5e-5 | [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 1.4e-6 | 5e-6 | [newton-tolerance](#newton-tolerance) |
| `2d-luzec-ssr` (CASE-006) | P2 | 4x2 | Darcy velocity, saturated cells | 2.6e-9 | 5e-9 | [seepage-tolerance](#seepage-tolerance) |
|  |  |  | displacement, last state | 2.2e-3 | 5e-3 | [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, along the curve | 1.6e-4 | 5e-4 | [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 1.6e-4 | 5e-4 | [newton-tolerance](#newton-tolerance) |
|  |  |  | pore pressure | 2.4e-10 | 5e-10 | [seepage-tolerance](#seepage-tolerance) |
| `2d-sloan2013-seepage` (CASE-007) | P1 | 4x2 | pore pressure, sorted values | 1.2e-13 | 1e-8 | [rounding](#rounding) |
| `3d-heterogeneous-seepage` (CASE-009) | P2 | 4x2 | pore pressure, sorted values | 9.5e-3 | 2e-2 | [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d) |
| `3d-heterogeneous-seepage-ssr-comsol` (CASE-010) | P2 | 4x2 | factor, along the curve | 1.2e-1 | 2e-1 | [interpolation-between-states](#interpolation-between-states), [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 5e-3 | 1e-2 | [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | largest displacement, last state | 1.9e-2 | 5e-2 | [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | pore pressure, sorted values | 1.4e-3 | 5e-3 | [edge-length-in-3d-seepage](#edge-length-in-3d-seepage), [p2-quadrature-in-3d](#p2-quadrature-in-3d) |
| `3d-homogeneous-ssr-p2-legacy-rollers` (CASE-018) | P2 | 4x2 | factor, along the curve | 2.5e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 2.5e-3 | 5e-3 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | largest displacement, last state | 5.1e-3 | 1e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
| `3d-siopt-ll` (CASE-020) | P2 | 4x2 | factor, along the curve | 4.1e-2 | 1e-1 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 4.3e-2 | 1e-1 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | largest displacement, last state | 1.3e-2 | 2e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
| `3d-siopt-ssr` (CASE-021) | P2 | 4x2 | factor, along the curve | 5.7e-3 | 1e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | factor, last state | 5.7e-3 | 1e-2 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
|  |  |  | largest displacement, last state | 1.9e-4 | 5e-4 | [p2-quadrature-in-3d](#p2-quadrature-in-3d), [newton-tolerance](#newton-tolerance) |
<!-- end of table: main -->

## Engine and its stored results

<!-- table: stored -->
| Case | Order | Layout | Quantity | Difference | Limit | Cause |
| --- | --- | --- | --- | --- | --- | --- |
| `2d-franz-dam-ssr` (CASE-001) | P2 | 4x2 | displacement, every state | 7.4e-4 | 2e-3 | [repeated-runs](#repeated-runs) |
|  |  |  | factor, every state | 2.1e-5 | 5e-5 | [repeated-runs](#repeated-runs) |
|  |  |  | pore pressure | 5.3e-7 | 1e-6 | [seepage-tolerance](#seepage-tolerance) |
|  |  |  | work, every state | 5.2e-9 | 1e-8 | [rounding](#rounding) |
| `2d-homogeneous-ssr` (CASE-003) | P2 | 4x2 | displacement, every state | 4.6e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 4.6e-11 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 8.7e-14 | 1e-8 | [rounding](#rounding) |
| `2d-kozinec-ssr` (CASE-005) | P2 | 4x2 | displacement, every state | 1.9e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 2.2e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 3.4e-15 | 1e-8 | [rounding](#rounding) |
| `2d-luzec-ssr` (CASE-006) | P2 | 4x2 | displacement, every state | 6.3e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 6.1e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | pore pressure | 1.4e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 7e-11 | 1e-8 | [rounding](#rounding) |
| `2d-sloan2013-seepage` (CASE-007) | P1 | 4x2 | pore pressure | 1.2e-13 | 1e-8 | [rounding](#rounding) |
| `3d-heterogeneous-seepage` (CASE-009) | P2 | 4x2 | pore pressure | 4.9e-16 | 1e-8 | [rounding](#rounding) |
| `3d-heterogeneous-ssr-p2` (CASE-011) | P2 | 4x2 | displacement, every state | 3.4e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 8.7e-11 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 4.4e-16 | 1e-8 | [rounding](#rounding) |
| `3d-heterogeneous-ssr-p4` (CASE-012) | P4 | 4x2 | displacement, every state (smoke run) | 6e-11 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state (smoke run) | 4.8e-13 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state (smoke run) | 1.1e-16 | 1e-8 | [rounding](#rounding) |
| `3d-homogeneous-ssr-default` (CASE-016) | P2 | 4x2 | displacement, every state | 5.5e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 1.7e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 3.1e-13 | 1e-8 | [rounding](#rounding) |
| `3d-homogeneous-ssr-p2` (CASE-017) | P2 | 4x2 | displacement, every state | 2.8e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 5.1e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 8.3e-14 | 1e-8 | [rounding](#rounding) |
| `3d-homogeneous-ssr-p2-legacy-rollers` (CASE-018) | P2 | 4x2 | displacement, every state | 5e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 1.1e-9 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 0 | 1e-8 | [rounding](#rounding) |
| `3d-siopt-ssr` (CASE-021) | P2 | 4x2 | displacement, every state | 9.9e-6 | 2e-5 | [one-more-newton-iteration](#one-more-newton-iteration) |
|  |  |  | factor, every state | 1.6e-6 | 5e-6 | [one-more-newton-iteration](#one-more-newton-iteration) |
|  |  |  | work, every state | 1.4e-14 | 1e-8 | [rounding](#rounding) |
<!-- end of table: stored -->

This check covers the change of the Newton acceptance between the two engine commits:
CASE-006 and CASE-017 are not affected by it.

**Number of ranks.** The stored runs and the runs above both have 4 ranks. The
number of threads (2 or 8) does not matter. The number of ranks does: the engine's
multigrid and its partition change, and each Newton solve stops at another point below
its tolerance. Largest differences to the run with 4x2, measured with `4e7f173` (CASE-002
with its settings before `0801253`):

| Case | Layouts | Factor | Displacement |
| --- | --- | --- | --- |
| CASE-003 | 1x4, 2x4, 8x1 | 1.2e-10 | 5.8e-10 |
| CASE-002 | 1x4, 2x4, 8x1 | 5.8e-4 | 1.7e-2 |
| CASE-006 | 1x4, 2x4, 8x1 | 5.0e-5 | 8.2e-4 |
| CASE-001 | 8x1 | 2.6e-5 | 7.2e-4 |
| CASE-017 | 8x1 | 2.9e-6 | 1.2e-4 |
| CASE-016 | 8x1, November engine, against 4x8 | 8.1e-5 | 2.6e-4 |

A test with the limit 1e-8 must therefore use 4 ranks.

## Engine with other rank counts

Each case ran with other numbers of MPI ranks at 8 cores and is compared state by state
with the run at 4x2. The table has the largest difference over the listed layouts.

<!-- table: ranks -->
| Case | Order | Layout | Quantity | Difference | Limit | Cause |
| --- | --- | --- | --- | --- | --- | --- |
| `2d-franz-dam-ssr` (CASE-001) | P2 | 8x1 | displacement, every state | 7.3e-4 | 1e-3 | [linear-tolerance](#linear-tolerance) |
|  |  |  | factor, every state | 2.6e-5 | 5e-5 | [linear-tolerance](#linear-tolerance) |
|  |  |  | pore pressure | 2.7e-11 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 5.4e-10 | 1e-9 | [linear-tolerance](#linear-tolerance) |
| `2d-homogeneous-ssr` (CASE-003) | P2 | 1x4, 2x4, 8x1 | displacement, every state | 5.5e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | factor, every state | 6.8e-11 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 8.7e-14 | 1e-8 | [rounding](#rounding) |
| `2d-luzec-ssr` (CASE-006) | P2 | 1x4, 2x4, 8x1 | displacement, every state | 8.2e-4 | 2e-3 | [linear-tolerance](#linear-tolerance) |
|  |  |  | factor, every state | 5e-5 | 1e-4 | [linear-tolerance](#linear-tolerance) |
|  |  |  | pore pressure | 2e-10 | 1e-8 | [rounding](#rounding) |
|  |  |  | work, every state | 8.4e-8 | 2e-7 | [linear-tolerance](#linear-tolerance) |
| `3d-homogeneous-ssr-p2` (CASE-017) | P2 | 8x1 | displacement, every state | 1.2e-4 | 2e-4 | [linear-tolerance](#linear-tolerance) |
|  |  |  | factor, every state | 2.9e-6 | 5e-6 | [linear-tolerance](#linear-tolerance) |
|  |  |  | work, every state | 3.1e-6 | 5e-6 | [linear-tolerance](#linear-tolerance) |
<!-- end of table: ranks -->

## Limit-load factors

<!-- table: limit-loads -->
| Case | Factor before | Factor now | Work | States | Layout | Ends by | The factor now is |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `2d-homogeneous-ll` (CASE-002) | 1.5334 | 1.5342 | 912.3 | 111 | 4x2 | relative slope | a limit factor |
| `2d-kozinec-ll` (CASE-004) | 1.1986 | 1.1354 | 1.732e+05 | 64 | 4x2 | relative slope | a limit factor |
| `3d-heterogeneous-ll` (CASE-008) | 12.3036 | 12.1975 | 8e+07 | 166 | 4x2 | largest work | the factor at this work, **not** a limit factor |
| `3d-homogeneous-ll` (CASE-014) | 1.8783 | 1.8675 | 4900 | 13 | 4x2 | largest work | the factor at this work, **not** a limit factor |
| `3d-siopt-ll` (CASE-020) | 2.2007 | 2.1981 | 3.6e+07 | 20 | 4x2 | largest work | the factor at this work, **not** a limit factor |
<!-- end of table: limit-loads -->

"Before" are the settings up to the engine commit `0801253`, measured with `cac4fba` at 4x2.
They changed because the old factors had two errors:

| Setting | Before | Now | Reason |
| --- | --- | --- | --- |
| Newton tolerance | 1e-4 | 1e-6 | near the limit a loose tolerance accepts a factor that is too high, by 5.6 % in CASE-004 |
| Linear tolerance | 1e-2 | 1e-1 | the factor hardly depends on it at a tight Newton tolerance |
| End of the path | factor grows by less than 1e-3 in a step | relative slope of the path below 0.005 | with small steps the increment is small long before the plateau |
| Largest number of states | 100 | 255 | the path takes more and smaller steps |

The relative slope is d(factor)/d(work) times work / factor. The largest work is as before.

**CASE-008, CASE-014 and CASE-020 end at the prescribed work while the factor still rises. Their
number is a factor at this work and not a limit factor.** Compare it only with a run to the
same work. The engine's study judges the limit factors from the end of longer or tighter
paths; these are estimates, not computed results:

| Case | Judged limit factor |
| --- | --- |
| CASE-002 | 1.536 (1.5358 to 1.537) |
| CASE-004 | 1.135 (1.1347 to 1.1355) |
| CASE-008 | only above 12.197 |
| CASE-014 | 1.95 (1.929 to 1.97) |
| CASE-020 | 2.3 (2.198 to about 2.35) |

The evidence is in `docs/limit-load-tolerance-study.md` of the engine. The old settings can still be
named: the profiles `direct-limit-load` and `limit-load-regularized` are unchanged.

**Other layouts.** CASE-002 and CASE-004 also ran at 2x4, and the engine's own catalog runs
all five at 4x8 (`614fa9c`, another PETSc build):

| Case | 4x2, this table | 2x4 | 4x8 |
| --- | --- | --- | --- |
| CASE-002 | 1.5342317, 111 states | 1.5342259, 111 states | 1.5342317, 111 states |
| CASE-004 | 1.1353836, 64 states | 1.1353603, 62 states | 1.1353589, 62 states |
| CASE-008 | 12.1975181, 166 states | not run | 12.1975181, 166 states |
| CASE-014 | 1.8674550, 13 states | not run | 1.8674550, 13 states |
| CASE-020 | 2.1980654, 20 states | not run | 2.1980654, 20 states |

The factors differ by at most 2.2e-5 in CASE-004, 3.8e-6 in CASE-002 and 5e-10 in the others.
CASE-004 amplifies rounding near its limit. The runs at 4x2 and 4x8 first have the same work and
factors within 5e-6; from state 51 on, their steps have other lengths. An engine
built with `ENGINE_NATIVE_KERNELS=ON` gives 1.1353606 and 63 states at 4x2. One build repeats its
own run in every bit. So the number of states is not a reference for this case, and its
last digits are not either: the test allows 1e-4 in the factor, and 3e-5 for CASE-002.

## Causes

### Rounding

Two runs of the engine with the same number of ranks do the same operations; threads
and compiler change only the order of sums. The limit 1e-8 leaves room for the
growth of rounding over a continuation.

### Newton tolerance

Both solvers accept a state when the residual is below 1e-4 of the load (1e-5 in some
profiles). They reach this point by different linear solvers and line searches, so
their states differ within the tolerance. Displacements differ more than factors where
the curve is flat. With the tolerance 1e-8 on both sides, the curves of CASE-003 agree
to 1.5e-5 instead of 4.4e-3, and CASE-017 with equal quadrature agrees to 7.5e-10 in
the factor and 1.1e-8 in the displacement at the last state.

CASE-002 now has the tolerance 1e-6, but the stored run of `main` has 1e-4. Up to the work 508 their
factors agree to 3e-6. Near the limit that of `main` is higher, by 3.5e-4 at its last work;
the engine with 1e-4 agreed with it to 2.5e-5 there. The five limit loads have new settings,
see [Limit-load factors](#limit-load-factors).

### Linear tolerance

The mesh is divided among the ranks, and the preconditioner depends on the division. The
linear systems are solved to a relative tolerance of 1e-2, so another number of ranks
gives other Newton steps. In a limit-load run the work of the first state also sets the
work step, so all later states move with it.

This was shown for CASE-002 with its settings before `0801253`, up to the work 600 (8 loaded states), at 2 and 8 ranks
against 4:

| Tolerances | Work and factor | Displacement | Factor at equal work |
| --- | --- | --- | --- |
| as in the case (Newton 1e-4, linear 1e-2) | 6.4e-4 | 6.4e-4 | 4.0e-7 |
| Newton 1e-5 only | 6.4e-4 | 6.4e-4 | 4.0e-7 |
| linear 1e-10 only | 6.7e-13 | 6.8e-13 | 7.1e-16 |
| Newton and linear 1e-6 | 2.8e-8 | 2.8e-8 | 1.8e-11 |

Beyond this work, runs with the linear tolerance 1e-10 at 2 and 4 ranks agree to 1e-12 up
to the work 638. There the run with 4 ranks ends with a numerical failure, so the last
states of the case were not compared at this tolerance.

### P2 quadrature in 3D

For P2 mechanics on tetrahedra the legacy backend and `main` use a rule of 11 points,
exact to degree 4, with one negative weight. The engine uses 24 points, exact to degree
6. The legacy extension was rebuilt outside this repository with the 24-point rule,
which it already has for P4:

| Case | Factor, 11 points | Factor, 24 points | Displacement, 11 | Displacement, 24 |
| --- | --- | --- | --- | --- |
| CASE-011 | 2.1e-3 | 1.5e-5 | 1.4e-2 | 6.2e-3 |
| CASE-017 | 2.7e-3 | 3.3e-6 | 1.2e-2 | 2.9e-4 |
| CASE-018 | 2.6e-3 | 2.8e-7 | 1.2e-2 | 4.4e-4 |
| CASE-021 | 5.7e-3 | 3.1e-7 | 2.6e-2 | 2.1e-5 |

For CASE-020 with its settings before `0801253`, which the legacy backend cannot serve, `main` itself ran with the 24-point
rule. Its factor at the work 3.6e7 became 2.20013 instead of 2.10689; the engine gives
2.19875. The difference fell from 4.4e-2 to 6.3e-4.

In 2D both solvers use the same number of points.

### Interpolation between states

The accepted states of two runs lie at different work. At the start of a strength
reduction the factor grows by 0.2 while the work changes by less than 0.1 %, so a tiny
shift of the work is a large change of the factor. Later, long steps on a bent curve
are replaced by straight lines. This is a property of the comparison along the curve,
not of the results; the last state has no such part.

### Edge length in 3D seepage

The width of the transition between saturated and dry depends on the shortest edge of
an element. For one of the six edges of a tetrahedron, the legacy backend, `main` and
the original MATLAB code use the z-coordinate of a wrong vertex. The engine uses the
correct one. With the edge corrected and the 24-point rule, the legacy pressures of
CASE-009 agree with the engine to 2.5e-5 instead of 9.1e-3; the 24-point rule alone
gives 8.7e-3.

### Seepage tolerance

The nonlinear seepage solves stop at a relative change of 1e-10 or a similar residual
and start from other linear solvers. In CASE-001, where conductivities differ by a
factor of 5e5, this leaves 1e-7…1e-6 in the pressure, also between two runs of
the older engine `4e7f173` with other layouts. The later states inherit it.

### Repeated runs

Up to `4e7f173`, two runs of the engine with more than one thread per rank differed in
the last digits, and some states amplify this. In CASE-001 the largest difference to the
stored run is 7e-4 in the displacement at the fifth of seven states. Two runs of the older
commit `07bdcf8` differed there by as much, and so does a run of `cac4fba` with 8 ranks.
The states before it agree to 1e-6.

With the settings of the engine's catalog, `cac4fba` repeats its runs. CASE-001 and
CASE-011 ran twice at 4x1 and twice at 4x2. Work, factor, displacement and all fields of
each pair are identical in every bit. Another number of threads still changes the order
of sums:

| Case | Factor, 4x1 and 4x2 | Displacement, 4x1 and 4x2 |
| --- | --- | --- |
| CASE-001 | 7.9e-8 | 5.4e-6 |
| CASE-011 | 1.3e-9 | 4.5e-8 |

### Start of the limit load

Since the engine commit `28337ea`, a limit load starts from the unloaded body. Before, the
state at zero load held the elastic solution. The second load step extrapolates from this
state, so its Newton iteration, and every later one, takes another path.

An engine built from `cac4fba` without this commit shows that nothing else changed. "As in
the case" compares the engine with and without the commit; "tight" does the same with the
Newton tolerance 1e-5 instead of 1e-4 and the linear tolerance 1e-4:

| Case | Without the commit, against `4e7f173` | As in the case | Tight |
| --- | --- | --- | --- |
| CASE-002 | 2.0e-12 | 1.1e-6 | 7.6e-9 |
| CASE-004 | 1.4e-12 | 5.7e-5 | 8.7e-15 |
| CASE-008 | 1.1e-11 | 6.7e-3 | not run |
| CASE-014 | 6.0e-14 | 1.4e-3 | 3.1e-9 |
| CASE-020 | 1.6e-11 | 1.2e-3 | 4.3e-10 |

The numbers are differences of the factor. All numbers of this section were measured with the
settings before `0801253`; they are the reason for the new ones.

**The tolerance does not fix the factor near the limit load.** The tolerance of 1e-4 bounds
the residual. In the last steps the factor still falls at a nearly constant rate when the
residual passes the tolerance, so the accepted factor is too high, before and after the
commit:

- **CASE-004.** The case ends at the factor 1.1986. The tight run ends at 1.1390, 5 %
  lower: above the work 1.656e5 it finds no state in 200 iterations. At the work 1.69e5
  the factor has then fallen to 1.158 and is still falling, but the case accepts 1.166
  after 6 iterations.
- **CASE-014.** At the last state the case gives 1.8783 (1.8802 with the old start), the
  tight run 1.8684, 0.6 % lower.
- **CASE-020.** 2.2007 and 2.1983, 0.1 % lower.

CASE-020 takes one step less because a small change of the factor made one step twice as
long. CASE-008 ends, as before, at the first state with a falling factor; it is now
reached at the work 7.70e7 instead of 7.89e7.

### One more Newton iteration

In CASE-021 the states 1 to 14 agree to 2e-10. At state 15 the stored run stopped with
the residual 9.998e-6, just below the tolerance 1e-5. The new run had 1.0001e-5 and made
one more iteration. The November engine at the layout 4x2 repeats the stored result
exactly, so the change of the engine moved the last digits, not the layout. The
difference is far below the tolerance of the solve.

## CASE-010

The case `3d-heterogeneous-seepage-ssr-comsol` asks for seepage forces and weight. The
engine's catalog applies the weight only, so the adapter's document is its own.

| Run | Work | Factor |
| --- | --- | --- |
| Engine, seepage forces and weight | 1.28294e7 | 1.41360 |
| `main`, stored | 1.28294e7 | 1.40661 |
| Engine catalog, weight only, stored | 7.8822e7 | 1.67082 |
| Legacy backend | 1.03550e7 | 1.90171 |

- **Engine and `main`** now agree to 5e-3, and their runs start at nearly the same work
  (2.716e6 and 2.712e6; weight only: 6.01e6). The gap to the catalog case came from the
  coupling. The rest comes from the edge length in the seepage solver and from the
  quadrature. `main` was run with the engine's choice of both, up to the work 2.82e6
  (tenth state, on the flat part of the curve):

  | Run | Factor at 2.82235e6 | Difference to the engine |
  | --- | --- | --- |
  | Engine | 1.367647 | |
  | `main`, stored | 1.364006 | 2.7e-3 |
  | `main`, 24 points and corrected edge length | 1.367649 | 1.3e-6 |

  The pressures then agree to 2e-16. With 24 points alone, the work of the first state
  still differs by 1.4e-3, almost as before. The remaining states up to 1.28e7 were not
  repeated (more than an hour). From the seventh state on, the stored run also stopped at
  its limit of 50 Newton iterations, with residuals of up to 1e-3 instead of 1e-4.
- **The legacy backend is wrong here.** It holds 3501 displacements in x and 2264 in z at
  nodes *inside* two material regions. The point groups `x_lock` and `z_lock` have the
  tags 1 and 2, and so have the volumes `slope_mass` and `general_foundation`; PETSc's
  option `-dm_plex_gmsh_mark_vertices`, which the extension sets, marks the vertices
  of both. An independent assembly gives the same load as reported by both backends, so
  the supports are the difference. The other compared cases have equal supports in both
  backends.

## Open differences

The cause of this difference to the stored result of `main` is not shown, so its rows
have no limit.

- **CASE-001, Franz dam.** The curves agree to 1e-5 up to the work 1.07376e8. At the last
  state the factor differs by 1.1e-3 and the displacement by 8e-2. There the curve is
  nearly flat. `main` stopped at its limit of 50 Newton iterations from the third state
  on, with residuals of 3e-5 instead of the required 1e-5. A run of the engine with a
  Newton tolerance of 1e-6 moved the factor by 3e-4 at the work 1.07375e8, so the
  tolerance matters in this region. That run ended before the last state and does not
  settle the cause.

## Cases not compared

CASE-015 is correct in the new case
[`v1-3d-homo-seepage-ssr-indirect`](../benchmarks/matlab-v1.0.0/README.md) only. The case
file named here is unchanged, because the published results refer to it.

<!-- table: exclusions -->
| Case | Not compared with | Reason |
| --- | --- | --- |
| `2d-franz-dam-ssr` (CASE-001) | legacy backend | the legacy seepage solver ignores the conductivities (k = 1 everywhere), so the pore pressure differs by 6 % |
| `2d-homogeneous-ll` (CASE-002) | legacy backend | the legacy backend solves these limit-load cases as direct strength reduction, a different problem |
| `2d-kozinec-ll` (CASE-004) | legacy backend | the legacy backend solves these limit-load cases as direct strength reduction, a different problem; also, the engine uses the unsaturated weight above the water level of the asset; the other solver ignores the level |
| `2d-kozinec-ssr` (CASE-005) | legacy backend | the engine uses the unsaturated weight above the water level of the asset; the other solver ignores the level |
| `2d-luzec-ssr` (CASE-006) | legacy backend | the legacy seepage solver ignores the conductivities (k = 1 everywhere), so the pore pressure differs by 6 % |
| `2d-sloan2013-seepage` (CASE-007) | legacy backend | the legacy seepage iteration does not converge (relative correction 4e-3 after 100 steps) |
| `3d-heterogeneous-ll` (CASE-008) | legacy backend | the legacy backend solves these limit-load cases as direct strength reduction, a different problem |
| `3d-heterogeneous-seepage-ssr-comsol` (CASE-010) | legacy backend | the legacy backend also holds nodes inside two material regions; see [CASE-010](#case-010) |
| `3d-heterogeneous-ssr-p4` (CASE-012) | legacy backend | P4 in 3D, a long run; not solved for this comparison |
| `3d-heterogeneous-ssr-p4-legacy-rollers` (CASE-013) | legacy backend | P4 in 3D, a long run; not solved for this comparison |
| `3d-homogeneous-ll` (CASE-014) | legacy backend | the legacy backend solves these limit-load cases as direct strength reduction, a different problem |
| `3d-homogeneous-seepage-ssr-concave` (CASE-015) | legacy backend | the case file uses another mesh asset than CASE-015 of the engine's catalog; not settled |
| `3d-homogeneous-ssr-default` (CASE-016) | legacy backend | same mesh and material as CASE-017, which is compared; it only runs to a larger work |
| `3d-homogeneous-ssr-p4` (CASE-019) | legacy backend | P4 in 3D, a long run; not solved for this comparison |
| `3d-siopt-ll` (CASE-020) | legacy backend | the legacy backend solves these limit-load cases as direct strength reduction, a different problem |
| `2d-kozinec-ll` (CASE-004) | `main` | the engine uses the unsaturated weight above the water level of the asset; the other solver ignores the level |
| `2d-kozinec-ssr` (CASE-005) | `main` | the engine uses the unsaturated weight above the water level of the asset; the other solver ignores the level |
| `3d-heterogeneous-ssr-p4` (CASE-012) | `main` | P4 in 3D, a long run; not solved for this comparison |
| `3d-heterogeneous-ssr-p4-legacy-rollers` (CASE-013) | `main` | P4 in 3D, a long run; not solved for this comparison |
| `3d-homogeneous-seepage-ssr-concave` (CASE-015) | `main` | the case file uses another mesh asset than CASE-015 of the engine's catalog; not settled |
| `3d-heterogeneous-ll` (CASE-008) | `main` | `main` leaves the base free to slide, the case file holds it |
| `3d-heterogeneous-ssr-p2` (CASE-011) | `main` | `main` leaves the base free to slide, the case file holds it |
| `3d-homogeneous-ll` (CASE-014) | `main` | `main` leaves the base free to slide, the case file holds it |
| `3d-homogeneous-ssr-default` (CASE-016) | `main` | `main` leaves the base free to slide, the case file holds it |
| `3d-homogeneous-ssr-p2` (CASE-017) | `main` | `main` leaves the base free to slide, the case file holds it |
| `3d-homogeneous-ssr-p4` (CASE-019) | `main` | P4 in 3D, a long run; not solved for this comparison |
| `3d-heterogeneous-seepage-ssr-comsol` (CASE-010) | stored engine run | the catalog case has another coupling (weight only), so the document is not the same |
| `3d-heterogeneous-ssr-p4-legacy-rollers` (CASE-013) | stored engine run | P4 in 3D, a long run; not solved for this comparison |
| `3d-homogeneous-seepage-ssr-concave` (CASE-015) | stored engine run | the case file uses another mesh asset than CASE-015 of the engine's catalog; not settled |
| `3d-homogeneous-ssr-p4` (CASE-019) | stored engine run | P4 in 3D, a long run; not solved for this comparison |
| `2d-homogeneous-ll` (CASE-002) | stored engine run | the case has other tolerances and another end since the engine commit `0801253`; see [Limit-load factors](#limit-load-factors) |
| `2d-kozinec-ll` (CASE-004) | stored engine run | the case has other tolerances and another end since the engine commit `0801253`; see [Limit-load factors](#limit-load-factors) |
| `3d-heterogeneous-ll` (CASE-008) | stored engine run | the case has other tolerances and another end since the engine commit `0801253`; see [Limit-load factors](#limit-load-factors) |
| `3d-homogeneous-ll` (CASE-014) | stored engine run | the case has other tolerances and another end since the engine commit `0801253`; see [Limit-load factors](#limit-load-factors) |
| `3d-siopt-ll` (CASE-020) | stored engine run | the case has other tolerances and another end since the engine commit `0801253`; see [Limit-load factors](#limit-load-factors) |
<!-- end of table: exclusions -->

The P4 case `3d-heterogeneous-ssr-p4` ran with the step limit of the validation suite
(5 states of 10). It is a smoke run and shows agreement of these states only.

## Run the comparison

```bash
pytest tests/parity                                   # record and document only
PETSC_SSR_PARITY=engine pytest tests/parity           # and 3 stored curves, 2 limit loads, 3 cases at 2 ranks
PETSC_SSR_PARITY=engine,legacy \
  PETSC_SSR_LEGACY_PYTHON=/path/to/python \
  pytest tests/parity                                 # and 5 cases with both backends
```

The second line needs `make engine`, the third also a Python that can import
`petsc_ssr.native._core`. Tests skip and say what is missing. The engine runs at 4x2;
`PETSC_SSR_PARITY_LAYOUT` changes it, with 4 ranks in any case.

To measure again, put runs in one directory as described in
`tests/parity/measure.py --help`, then:

```bash
python tests/parity/measure.py measure --runs DIR --stored NOVEMBER_RESULTS
python tests/parity/measure.py table
```

A new row has no cause and fails the tests until someone fills in `cause` and `limit`
in the record, or marks it `open`.
