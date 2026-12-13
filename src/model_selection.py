"""The seven models compared in the OrgPhosRate benchmark, and the common feature set used for the head-to-head comparison.

Every script that runs or reports the comparison reads this file, so the model set is defined in one place.
"""

# descriptor-based regressors (src/benchmark_models.py), in order of increasing flexibility
DESCRIPTOR_MODELS = ['Ridge', 'SVR (RBF)', 'Gaussian process', 'Random forest', 'Extra trees', 'LightGBM']
# graph neural network (src/mpnn_benchmark.py)
SELECTED_MPNN = ['MPNN (scratch)']
SELECTED_MODELS = DESCRIPTOR_MODELS + SELECTED_MPNN
BASELINE = 'Mean baseline'
# all descriptor models are compared head-to-head on this feature set (the MPNNs use the molecular graph)
COMMON_FEATURES = 'Physics'

DISPLAY = {
    'Ridge': 'Ridge regression', 'SVR (RBF)': 'SVR (RBF kernel)', 'Gaussian process': 'Gaussian process',
    'Random forest': 'Random forest', 'Extra trees': 'Extra trees', 'LightGBM': 'Gradient boosting (LightGBM)',
    'MPNN (scratch)': 'D-MPNN',
    'Mean baseline': 'Mean predictor',
}

# Selection of the released model: among the descriptor models on the physics descriptors, the one with the lowest
# grouped-CV MAE, accepted only if no other descriptor model has a lower LOCO MAE and a lower 77 K MAE at the same time.
def select_main(comparison_csv):
    """Apply the selection rule to results/benchmark/model_comparison.csv; returns (model, feature set)."""
    import pandas as pd
    c = pd.read_csv(comparison_csv)
    c = c[c.model.isin(DESCRIPTOR_MODELS) & (c.features == COMMON_FEATURES)].sort_values('CV_MAE')
    for _, r in c.iterrows():
        better = c[(c.LOCO_MAE < r.LOCO_MAE) & (c.EXT77K_MAE < r.EXT77K_MAE)]
        if not len(better):
            return r.model, r.features
    return c.iloc[0].model, c.iloc[0].features
