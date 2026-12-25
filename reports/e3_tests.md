| metric   | A              | B          |     A-B |      p |   p (Holm) |
|:---------|:---------------|:-----------|--------:|-------:|-----------:|
| nll      | single + T     | single     | -0.0310 | 0.0629 |     1.0000 |
| nll      | mc_dropout + T | mc_dropout | -0.0300 | 0.0660 |     1.0000 |
| nll      | ensemble + T   | ensemble   |  0.0064 | 0.3402 |     1.0000 |
| nll      | mc_dropout     | single     | -0.0010 | 0.0992 |     1.0000 |
| nll      | mc_dropout + T | single + T | -0.0001 | 0.7409 |     1.0000 |
| nll      | ensemble       | single     | -0.0870 | 0.0002 |     0.0045 |
| nll      | ensemble + T   | single + T | -0.0496 | 0.0020 |     0.0437 |
| brier    | single + T     | single     | -0.0022 | 0.3930 |     1.0000 |
| brier    | mc_dropout + T | mc_dropout | -0.0021 | 0.4014 |     1.0000 |
| brier    | ensemble + T   | ensemble   |  0.0012 | 0.2723 |     1.0000 |
| brier    | mc_dropout     | single     | -0.0001 | 0.6449 |     1.0000 |
| brier    | mc_dropout + T | single + T | -0.0000 | 0.9644 |     1.0000 |
| brier    | ensemble       | single     | -0.0261 | 0.0015 |     0.0369 |
| brier    | ensemble + T   | single + T | -0.0227 | 0.0016 |     0.0371 |
| ece      | single + T     | single     | -0.0171 | 0.0430 |     0.7311 |
| ece      | mc_dropout + T | mc_dropout | -0.0187 | 0.0187 |     0.3541 |
| ece      | ensemble + T   | ensemble   |  0.0003 | 0.9573 |     1.0000 |
| ece      | mc_dropout     | single     |  0.0005 | 0.7654 |     1.0000 |
| ece      | mc_dropout + T | single + T | -0.0011 | 0.7334 |     1.0000 |
| ece      | ensemble       | single     | -0.0277 | 0.0167 |     0.3332 |
| ece      | ensemble + T   | single + T | -0.0103 | 0.1867 |     1.0000 |
| qwk      | mc_dropout     | single     | -0.0006 | 0.5306 |     1.0000 |
| qwk      | mc_dropout + T | single + T | -0.0006 | 0.5306 |     1.0000 |
| qwk      | ensemble       | single     |  0.0209 | 0.0186 |     0.3541 |
| qwk      | ensemble + T   | single + T |  0.0216 | 0.0134 |     0.2823 |
