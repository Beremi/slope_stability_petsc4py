# The scripts of MATLAB slope_stability v1.0.0

One case for every run that the scripts of
[sysala/slope_stability](https://github.com/sysala/slope_stability) v1.0.0 make, with
the scripts' own data: mesh, material, supports, water, element order and stopping
rules. A script that continues first indirectly and then directly has two cases. A
script with a choice of the Davis approach or of the mesh has one case per choice.

The published comparisons of this repository refer to the older cases in
[`benchmarks/cases`](../cases). They stay as they are, also where their data differ from
the scripts.

```bash
petsc-ssr run benchmarks/matlab-v1.0.0/v1-2d-homo-ssr-direct/case.toml \
  --layout 4x1 --output .local/v1-direct
```

Each case is the same problem as one variant of the engine's set
`extern/slope_stability_petsc/cases/matlab-v1.0.0`.
`tests/engine/test_matlab_v1_cases.py` compiles both and compares their `problem_id`.
The engine's `docs/matlab-v1.0.0-cases.md` lists the data and compares the results with
the report on v1.0.0.

| Script | Case | Engine variant | Element |
| --- | --- | --- | --- |
| `SIOPT_LL.m` | [v1-siopt-ll](v1-siopt-ll/case.toml) | CASE-020 `v1-limit-load` | P2 |
| `SIOPT_SSR.m` | [v1-siopt-ssr-indirect](v1-siopt-ssr-indirect/case.toml) | CASE-021 `v1-indirect` | P2 |
| `slope_stability_2D_Franz_dam_SSR.m` | [v1-2d-franz-dam-ssr-indirect](v1-2d-franz-dam-ssr-indirect/case.toml) | CASE-001 `v1-indirect` | P2 |
| `slope_stability_2D_Franz_dam_SSR.m` | [v1-2d-franz-dam-ssr-direct](v1-2d-franz-dam-ssr-direct/case.toml) | CASE-001 `v1-direct` | P2 |
| `slope_stability_2D_homo_LL.m` | [v1-2d-homo-ll](v1-2d-homo-ll/case.toml) | CASE-002 `v1-limit-load` | P2 |
| `slope_stability_2D_homo_SSR.m` | [v1-2d-homo-ssr-indirect](v1-2d-homo-ssr-indirect/case.toml) | CASE-003 `v1-indirect` | P2 |
| `slope_stability_2D_homo_SSR.m` | [v1-2d-homo-ssr-direct](v1-2d-homo-ssr-direct/case.toml) | CASE-003 `v1-direct` | P2 |
| `slope_stability_2D_homo_SSR.m` | [v1-2d-homo-ssr-davis-a](v1-2d-homo-ssr-davis-a/case.toml) | CASE-003 `v1-davis-a` | P2 |
| `slope_stability_2D_homo_SSR.m` | [v1-2d-homo-ssr-davis-c](v1-2d-homo-ssr-davis-c/case.toml) | CASE-003 `v1-davis-c` | P2 |
| `slope_stability_2D_homo_SSR_surface_load.m` | [v1-2d-homo-ssr-surface-load-indirect](v1-2d-homo-ssr-surface-load-indirect/case.toml) | CASE-024 `v1-indirect` | P2 |
| `slope_stability_2D_Kozinec_LL.m` | [v1-2d-kozinec-ll](v1-2d-kozinec-ll/case.toml) | CASE-004 `v1-limit-load` | P2 |
| `slope_stability_2D_Kozinec_SSR.m` | [v1-2d-kozinec-ssr-indirect](v1-2d-kozinec-ssr-indirect/case.toml) | CASE-005 `v1-indirect` | P4 |
| `slope_stability_2D_Kozinec_SSR.m` | [v1-2d-kozinec-ssr-indirect-p2](v1-2d-kozinec-ssr-indirect-p2/case.toml) | CASE-005 `v1-indirect-p2` | P2 |
| `slope_stability_2D_Luzec_SSR.m` | [v1-2d-luzec-ssr-indirect](v1-2d-luzec-ssr-indirect/case.toml) | CASE-006 `v1-indirect` | P2 |
| `slope_stability_2D_Sloan2013_SSR.m` | [v1-2d-sloan2013-ssr-seepage](v1-2d-sloan2013-ssr-seepage/case.toml) | CASE-007 `v1-seepage` | P4 |
| `slope_stability_2D_Sloan2013_SSR.m` | [v1-2d-sloan2013-ssr-indirect](v1-2d-sloan2013-ssr-indirect/case.toml) | CASE-022 `v1-indirect` | P4 |
| `slope_stability_3D_hetero_LL.m` | [v1-3d-hetero-ll](v1-3d-hetero-ll/case.toml) | CASE-008 `v1-limit-load` | P2 |
| `slope_stability_3D_hetero_seepage_SSR.m` | [v1-3d-hetero-seepage-ssr-seepage](v1-3d-hetero-seepage-ssr-seepage/case.toml) | CASE-009 `v1-seepage` | P2 |
| `slope_stability_3D_hetero_seepage_SSR.m` | [v1-3d-hetero-seepage-ssr-indirect](v1-3d-hetero-seepage-ssr-indirect/case.toml) | CASE-023 `v1-indirect` | P2 |
| `slope_stability_3D_hetero_seepage_SSR_comsol.m` | [v1-3d-hetero-seepage-ssr-comsol-indirect](v1-3d-hetero-seepage-ssr-comsol-indirect/case.toml) | CASE-010 `v1-indirect` | P2 |
| `slope_stability_3D_hetero_SSR.m` | [v1-3d-hetero-ssr-indirect](v1-3d-hetero-ssr-indirect/case.toml) | CASE-011 `v1-indirect` | P2 |
| `slope_stability_3D_homo_LL.m` | [v1-3d-homo-ll](v1-3d-homo-ll/case.toml) | CASE-014 `v1-limit-load` | P2 |
| `slope_stability_3D_homo_seepage_SSR.m` | [v1-3d-homo-seepage-ssr-indirect](v1-3d-homo-seepage-ssr-indirect/case.toml) | CASE-015 `v1-indirect` | P2 |
| `slope_stability_3D_homo_SSR.m` | [v1-3d-homo-ssr-indirect](v1-3d-homo-ssr-indirect/case.toml) | CASE-018 `v1-indirect` | P2 |
| `slope_stability_3D_homo_SSR.m` | [v1-3d-homo-ssr-direct](v1-3d-homo-ssr-direct/case.toml) | CASE-018 `v1-direct` | P2 |
| `slope_stability_3D_homo_SSR.m` | [v1-3d-homo-ssr-indirect-uniform](v1-3d-homo-ssr-indirect-uniform/case.toml) | CASE-018 `v1-indirect-uniform` | P2 |
| `slope_stability_3D_homo_SSR.m` | [v1-3d-homo-ssr-direct-uniform](v1-3d-homo-ssr-direct-uniform/case.toml) | CASE-018 `v1-direct-uniform` | P2 |
| `slope_stability_3D_homo_SSR_surface_load.m` | [v1-3d-homo-ssr-surface-load-indirect](v1-3d-homo-ssr-surface-load-indirect/case.toml) | CASE-025 `v1-indirect` | P2 |
| `slope_stability_3D_homo_SSR_surface_load.m` | [v1-3d-homo-ssr-surface-load-direct](v1-3d-homo-ssr-surface-load-direct/case.toml) | CASE-025 `v1-direct` | P2 |

## What differs from the older cases

- **CASE-015.** `3d-homogeneous-seepage-ssr-concave` names the mesh asset
  `3d_hetero_seepage_transition`, which is another problem than its script solves.
  `v1-3d-homo-seepage-ssr-indirect` has the slope and the water level of the script. The
  older case is not corrected.
- **Kozinec.** These cases use the material table of v1.0.0, in the asset `2d_kozinec_v1`.
- **Homogeneous slopes.** The scripts' P2 meshes have edge nodes that do not lie in
  the middle of their edges. The meshes `structured_h*.msh` keep them.
- **Surface loads.** The two `surface-load` scripts press on the crest with 50 kPa.
- **Limit loads.** These cases keep the rules of the scripts: the Newton tolerance 1e-4, and
  an end at a factor increment below 1e-3 or at the largest work. No smallest work step
  ends them (`d_lambda_min = 1e-12`), only five reductions in a row. The older cases now
  use a tighter tolerance and another end; see
  [Limit-load factors](../../docs/engine-parity.md#limit-load-factors).
- **Relaxed states.** The indirect scripts accept a state at ten times the
  tolerance when the Newton iteration stalls. The profiles `v1-indirect-*` allow this with
  `accept_relaxed`. A run that used it has the outcome `accepted_relaxed`.

## Limits

- The cases need the engine backend. The legacy backend refuses the Davis approaches A
  and C and the curved meshes. It has no `normal-pressure` load, solves limit load as
  strength reduction and ignores conductivities, so it also gives other results for most
  of the rest.
- The solver settings (linear tolerances, multigrid, halvings of a Newton step) are
  those of the engine's catalog, not of MATLAB.
- There are no notebooks here, and `petsc-ssr benchmark list` and
  `case validate --all` cover `benchmarks/cases` only.
