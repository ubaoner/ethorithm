# Test fixtures

`berlin_random_60_<seed>.txt`: walking-distance matrices between 60 random nodes of the Berlin walk graph of
ethorithm-sim (OpenStreetMap data, © OpenStreetMap contributors, ODbL 1.0; snapshot 2026-11-21T18:08:52Z),
made with its `tools/berlin/pool_matrix` (`random <seed> 60`). Format: n, then the n*n row-major costs in
metres. Their optimal tour lengths were proven independently with the HiGHS MIP solver:

| File | Optimum (m) |
|---|---|
| `berlin_random_60_1060.txt` | 36854.9 |
| `berlin_random_60_7060.txt` | 38934.8 |
