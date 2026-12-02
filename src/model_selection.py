"""The eight models compared in the OrgPhosRate paper, and the common feature set used for the head-to-head comparison.

Every script that reports or plots the comparison (make_figures.py, the manuscript build) reads this file, so the
model set is defined in one place. Other variants that src/mpnn_benchmark.py can run (graph + descriptor readout,
multitask kp + tau_p) are exploratory and are written to results/benchmark/exploratory/.
"""

# descriptor-based regressors (src/benchmark_models.py), in order of increasing flexibility
DESCRIPTOR_MODELS = ['Ridge', 'SVR (RBF)', 'Gaussian process', 'Random forest', 'Extra trees', 'LightGBM']
# graph neural networks (src/mpnn_benchmark.py)
SELECTED_MPNN = ['MPNN (scratch)', 'MPNN pretrained (TADF kISC/kr + fluorescence kr)']
SELECTED_MODELS = DESCRIPTOR_MODELS + SELECTED_MPNN
BASELINE = 'Mean baseline'
# all descriptor models are compared head-to-head on this feature set (the MPNNs use the molecular graph)
COMMON_FEATURES = 'Physics + all transfer + xTB'

DISPLAY = {
    'Ridge': 'Ridge regression', 'SVR (RBF)': 'SVR (RBF kernel)', 'Gaussian process': 'Gaussian process',
    'Random forest': 'Random forest', 'Extra trees': 'Extra trees', 'LightGBM': 'Gradient boosting (LightGBM)',
    'MPNN (scratch)': 'D-MPNN', 'MPNN pretrained (TADF kISC/kr + fluorescence kr)': 'D-MPNN, pretrained (transfer)',
    'Mean baseline': 'Mean predictor',
}
