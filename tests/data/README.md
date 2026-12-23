# Test fixtures

`berlin_random_60_<seed>.txt`: walking-distance matrices between 60 random nodes of a Berlin walk graph.
They were made with a separate tool from OpenStreetMap data (© OpenStreetMap contributors, ODbL 1.0;
snapshot 2026-11-21T18:08:52Z). Format: n, then the n*n row-major costs in metres. Their optimal tour
lengths were proven independently with the HiGHS MIP solver:

| File | Optimum (m) |
|---|---|
| `berlin_random_60_1060.txt` | 36854.9 |
| `berlin_random_60_7060.txt` | 38934.8 |
