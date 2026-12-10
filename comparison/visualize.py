import numpy as np
import pandas as pd
import torch
import warnings
warnings.filterwarnings("ignore")

from utils.Paths import COMP_FIGS, SWEEP_SEP_WEIGHTS, SWEEP_DMD_WEIGHTS, make_dirs
from utils.Painter import Panel, PairedGrid
from utils.Metrics import get_all_metrics, delta_rel, summarize
from utils.Scenario import MATERIALS, MATERIALS_alpha, FINE, N_TEST_PER_MATERIAL, get_fine_test
from models.SEP_DeepONet import SEP_DeepONet
from models.DMD_DeepONet import DMD_DeepONet
from comparison.SEP_DeepONet import predict as sep_predict
from comparison.DMD_DeepONet import build_tensors, make_grid, predict as dmd_predict


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    make_dirs()
    
    sep_30 = SEP_DeepONet.load(f"{SWEEP_SEP_WEIGHTS}/base_best.pt", device)
    sep_50 = SEP_DeepONet.load(f"{SWEEP_SEP_WEIGHTS}/pres51_best.pt", device)
    dmd_10 = DMD_DeepONet.load(f"{SWEEP_DMD_WEIGHTS}/k10_best.pt", device)
    dmd_30 = DMD_DeepONet.load(f"{SWEEP_DMD_WEIGHTS}/base_best.pt", device)
    
    xs = torch.linspace(0, 1, FINE, device = device)[:, None]
    t_end = torch.ones(1, 1, device = device)
    grid = make_grid(device)
    
    
    def predict_sep(model, T0, alpha):
        return sep_predict(model, T0, alpha, xs, t_end, device)[0]
    
    def predict_dmd(model, sol, k, rank):
        f, modes, dyn, y = build_tensors([sol], k, rank)
        return dmd_predict(model, f.to(device), modes.to(device), dyn.to(device), grid)[0]
    
    
    order = sorted(MATERIALS, key = MATERIALS.get)
    refs = get_fine_test()
    n = N_TEST_PER_MATERIAL
    
    prefixes = ["SEP30", "SEP50", "DMD10", "DMD30"]
    labels = [r"SEP $P_c=30$", r"SEP $P_c=50$", r"DMD $k=10$", r"DMD $k=30$"]
    
    rows = []
    mean_T0 = {}
    mean_gt = {}
    mean_pred = {}
    mean_err = {}
    
    for prefix in prefixes:
        mean_pred[prefix] = {}
        mean_err[prefix] = {}
    
    for name in order:
        mean_T0[name] = 0.0
        mean_gt[name] = np.zeros((FINE, FINE))
        for prefix in prefixes:
            mean_pred[prefix][name] = np.zeros((FINE, FINE))
            mean_err[prefix][name] = np.zeros((FINE, FINE))
    
    for name, T0, sol in refs:
        gt = torch.tensor(sol[-1], dtype = torch.float32, device = device)
        
        with torch.no_grad():
            preds = { "SEP30": predict_sep(sep_30, T0, MATERIALS[name]),
                      "SEP50": predict_sep(sep_50, T0, MATERIALS[name]),
                      "DMD10": predict_dmd(dmd_10, sol, 10, 9),
                      "DMD30": predict_dmd(dmd_30, sol, 30, 10) }
        
        row = {"material": name}
        for prefix in prefixes:
            row.update(get_all_metrics(preds[prefix], gt, prefix, u_max = T0))
        rows.append(row)
        
        gt = gt.cpu().numpy()
        mean_T0[name] += T0 / n
        mean_gt[name] += gt / n
        for prefix in prefixes:
            pred = preds[prefix].cpu().numpy()
            mean_pred[prefix][name] += pred / n
            mean_err[prefix][name] += np.abs(pred - gt) / n
    
    
    # data tables
    df = pd.DataFrame(rows)
    cols = ["L2_SEP30", "L2_SEP50", "L2_DMD10", "L2_DMD30",
            "MSE_SEP30", "MSE_SEP50", "MSE_DMD10", "MSE_DMD30",
            "Emax_SEP30", "Emax_SEP50", "Emax_DMD10", "Emax_DMD30"]
    table = summarize(df, cols, order)
    table["dL2"] = delta_rel(table["L2_DMD30"], table["L2_SEP50"])
    table["dMSE"] = delta_rel(table["MSE_DMD30"], table["MSE_SEP50"])
    
    pd.set_option("display.width", 250)
    print(f"\nAvg of {len(df)} simulations")
    print(table.T.to_string(float_format = "{:.4e}".format))
    
    
    # figure
    row_labels = []
    for name in order:
        row_labels.append(f"{name}\n" + r"$\alpha_f$" + f"={MATERIALS_alpha[name]:.2f}")
    
    paired = PairedGrid(len(order), len(prefixes), row_labels, labels)
    
    for j, name in enumerate(order):
        T0 = mean_T0[name]
        vmax = (mean_gt[name] / T0).max()
        paired.set_reference(j, Panel(mean_gt[name].T / T0, vmin = 0.0, vmax = vmax))
        
        for i, prefix in enumerate(prefixes):
            solution = Panel(mean_pred[prefix][name].T / T0, vmin = 0.0, vmax = vmax)
            error = Panel(mean_err[prefix][name].T / T0, cmap = "magma", vmin = 0.0, vmax = 0.1,
                          text = f"L2 {table.loc[name, 'L2_' + prefix]:.3f}")
            paired.set_pair(j, i, solution, error)
    
    paired.save(f"{COMP_FIGS}/fig_modelos")
    print("Fig saved at", COMP_FIGS)
