"""mLANet results as reported in the paper (look-back 720), for comparison only.

Source: Jiang et al., Knowledge-Based Systems 325 (2025) 113971, Table 3 (ETT sets) and Table 2 (Weather, Electricity, Traffic); mLANet columns. Standardised scale.
Used to print deltas; never used for training, selection or tuning.
"""
PAPER_TABLE3 = {  # dataset -> {horizon: (MSE, MAE)}
    "ETTh1": {96: (0.350, 0.380), 192: (0.392, 0.407), 336: (0.424, 0.428), 720: (0.446, 0.464)},
    "ETTh2": {96: (0.266, 0.325), 192: (0.333, 0.371), 336: (0.363, 0.396), 720: (0.392, 0.427)},
    "ETTm1": {96: (0.280, 0.331), 192: (0.321, 0.357), 336: (0.354, 0.378), 720: (0.411, 0.409)},
    "ETTm2": {96: (0.154, 0.239), 192: (0.210, 0.280), 336: (0.272, 0.321), 720: (0.352, 0.375)},
    "Weather": {96: (0.139, 0.179), 192: (0.185, 0.224), 336: (0.235, 0.266), 720: (0.304, 0.316)},
    "Electricity": {96: (0.130, 0.224), 192: (0.153, 0.244), 336: (0.166, 0.259), 720: (0.190, 0.282)},
    "Traffic": {96: (0.367, 0.245), 192: (0.392, 0.257), 336: (0.408, 0.265), 720: (0.448, 0.285)},
}
TARGET_TOLERANCE = 0.005   # initial comparison target, not an unconditional pass/fail criterion
