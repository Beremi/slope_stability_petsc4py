# 3D homogeneous SSR P4

This 3D case runs a config-driven shear strength reduction (SSR) analysis using asset `3d_homo_slope` and mesh variant `adaptive_family_a_l1`.

## Run

```bash
./run.sh
```

## Case Inputs

- Case config: [`case.toml`](case.toml)
- Asset: `3d_homo_slope`
- Mesh variant: `adaptive_family_a_l1`
- Mesh support profile: `glued_bottom`
- Solver profile: `pmg-deflated-baseline`
- Newton profile: `indirect-regularized-dlambda-stop`
- Analysis: `ssr`
- Element order: `P4`

Geometry, materials, hydraulic behavior, and boundary conditions are defined in [`../../../meshes/3d_homo_slope/definition.py`](../../../meshes/3d_homo_slope/definition.py).
