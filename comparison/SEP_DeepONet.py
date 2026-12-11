import os
import torch
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from utils.Paths import SWEEP_SEP_WEIGHTS, SWEEP_SEP_LOGS, make_dirs
from utils.Metrics import rel_l2, get_all_metrics
from utils.Scenario import ALPHA_MIN, ALPHA_MAX, DIM_MESH, T_SIZE, TOTAL_TIME, MATERIALS, FINE, get_val_set, get_fine_test
from models.SEP_DeepONet import SEP_DeepONet, derivate


n_epochs = 50000
log_every = 1000

DEFAULTS = dict(lr = 1e-3, hidden = 50, latent_dim = 50, rank = 50, w_res = 4.0, p_res = 31, seed = 1234)

RUNS = [ dict(tag = "base"),
         dict(tag = "wres1", w_res = 1.0),
         dict(tag = "wres10", w_res = 10.0),
         dict(tag = "lr5e-4", lr = 5e-4),
         dict(tag = "lr2e-3", lr = 2e-3),
         dict(tag = "pres51", p_res = 51) ]


def predict(model, T0, a, x, t, device):
    u0 = torch.tensor([[T0]], device = device)
    a_t = torch.tensor([[a]], device = device)
    return model(u0, x, x, t, a_t)[0, :, :, :, 0].permute(2, 0, 1)

def train(tag, vals, device, lr, hidden, latent_dim, rank, w_res, p_res, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    n_train = 25
    p_ic, p_bc = 51, 51
    
    lin = lambda n: torch.linspace(0, 1, n, device = device)[:, None]
    alpha_grid = lambda n: torch.logspace(np.log10(ALPHA_MIN), np.log10(ALPHA_MAX), n, device = device)[:, None]
    
    u_tr = lin(n_train)
    B = n_train
    
    x_ic = y_ic = lin(p_ic + 2)[1:-1]
    t_ic = torch.zeros(1, 1, device = device)
    a_ic = alpha_grid(p_ic)
    
    x_edge = torch.tensor([[0.0], [1.0]], device = device)
    x_bc = y_bc = t_bc = lin(p_bc)
    a_bc = alpha_grid(p_bc)
    
    x_r = y_r = t_r = lin(p_res)
    a_r = alpha_grid(p_res)
    
    x_te = lin(DIM_MESH)
    t_te = lin(T_SIZE)
    
    last_path = f"{SWEEP_SEP_WEIGHTS}/{tag}_last.pt"


    if os.path.exists(last_path):
        model = SEP_DeepONet.load(last_path, device)
    else:
        model = SEP_DeepONet(branch_dim = [1, hidden, hidden, hidden, hidden, hidden, latent_dim],
                             trunk_dim = [1, hidden, hidden, hidden, hidden, hidden, latent_dim],
                             rank = rank).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma = 0.9**(1/2000))
    
    def val_error():
        errs = []
        with torch.no_grad():
            for T0, a, s in vals:
                errs.append(rel_l2(predict(model, T0, a, x_te, t_te, device), s))
        return float(np.mean(errs))
    
    start = 0
    train_losses, val_losses, log_epochs = [], [], []
    best_val = float("inf")
    
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location = device)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start = ckpt["epoch"]
        
        log = pd.read_csv(f"{SWEEP_SEP_LOGS}/{tag}.csv")
        log = log[log["Epoch"] <= start]
        log_epochs = log["Epoch"].tolist()
        train_losses = log["Train Loss"].tolist()
        val_losses = log["Val L2"].tolist()
        best_val = min(val_losses)
        print(f"{tag} resuming from epoch {start}")
        
    for epoch in range(start, n_epochs):
        model.train()
        
        pred_ic = model(u_tr, x_ic, y_ic, t_ic, a_ic)
        loss_ic = ((pred_ic - u_tr.view(B, 1, 1, 1, 1)) ** 2).mean()
        
        loss_bc = 0.5 * (model(u_tr, x_edge, y_bc, t_bc, a_bc).pow(2).mean()
                         + model(u_tr, x_bc, x_edge, t_bc, a_bc).pow(2).mean())
        
        f_init = model.branch_net(u_tr)
        fx, _, fx2 = derivate(model.trunk_x, x_r)
        fy, _, fy2 = derivate(model.trunk_y, y_r)
        ft, ft1, _ = derivate(model.trunk_t, t_r)
        fa = model.trunk_alpha(a_r)
        fa_alpha = TOTAL_TIME * a_r * fa
        
        u_t = model.contract(f_init, fx, fy, ft1, fa)
        u_xx = model.contract(f_init, fx2, fy, ft, fa_alpha)
        u_yy = model.contract(f_init, fx, fy2, ft, fa_alpha)
        loss_res = ((u_t - u_xx - u_yy) ** 2).mean()
        
        loss = loss_ic + loss_bc + w_res * loss_res
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if (epoch + 1) % log_every == 0:
            model.eval()
            
            val_loss = val_error()
            if val_loss < best_val:
                best_val = val_loss
                model.save(f"{SWEEP_SEP_WEIGHTS}/{tag}_best.pt", epoch + 1, optimizer, scheduler)
            
            model.save(last_path, epoch + 1, optimizer, scheduler)
            
            log_epochs.append(epoch + 1)
            train_losses.append(loss.item())
            val_losses.append(val_loss)
            
            print(f"[{tag}] epoch {epoch + 1}/{n_epochs} - train {loss.item():.4e} - val L2 {val_loss:.4e}")
            
            pd.DataFrame({"Epoch": log_epochs, "Train Loss": train_losses,
                          "Val L2": val_losses}).to_csv(f"{SWEEP_SEP_LOGS}/{tag}.csv", index = False)
            
    model.save(f"{SWEEP_SEP_WEIGHTS}/{tag}_final.pt", n_epochs, optimizer, scheduler)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    make_dirs()
    
    pending = []
    for run in RUNS:
        if not os.path.exists(f"{SWEEP_SEP_WEIGHTS}/{run['tag']}_final.pt"):
            pending.append(run["tag"])
    
    if len(pending) > 0:
        print("Processing validation data")
        vals = []
        for dataset in get_val_set().values():
            alpha = dataset.kwargs["alpha"]
            for sol in dataset:
                T0 = float(sol[0][1][1])
                sol_tensor = torch.tensor(sol, dtype = torch.float32, device = device)
                vals.append((T0, alpha, sol_tensor))
    
    refs = get_fine_test()
    xs = torch.linspace(0, 1, FINE, device = device)[:, None]
    t_end = torch.ones(1, 1, device = device)
    
    summary = []
    by_material = []
    for run in RUNS:
        cfg = dict(DEFAULTS)
        cfg.update({key: v for key, v in run.items() if key != "tag"})
        tag = run["tag"]
        
        
        if not os.path.exists(f"{SWEEP_SEP_WEIGHTS}/{tag}_final.pt"):
            print(f"\n=== {tag} ===")
            train(tag, vals, device, **cfg)
        
        path = f"{SWEEP_SEP_WEIGHTS}/{tag}_best.pt"
        model = SEP_DeepONet.load(path, device)
        
        rows = []
        for name, T0, sol in refs:
            with torch.no_grad():
                pred = predict(model, T0, MATERIALS[name], xs, t_end, device)[0]
            truth = torch.tensor(sol[-1], dtype = torch.float32, device = device)
            m = get_all_metrics(pred, truth, "x", u_max = T0)
            rows.append({"material": name, "L2": m["L2_x"], "MSE": m["MSE_x"], "Emax": m["Emax_x"]})
        df = pd.DataFrame(rows)
        
        row = {"config": tag}
        row.update(df[["L2", "MSE", "Emax"]].mean().to_dict())
        summary.append(row)
        
        per = df.groupby("material")[["L2", "MSE", "Emax"]].mean()
        per.insert(0, "config", tag)
        by_material.append(per.reset_index())
        print(f"{tag}: L2 {row['L2']:.4f} - MSE {row['MSE']:.3e} - Emax {row['Emax']:.3e}")
    
    pd.DataFrame(summary).to_csv(f"{SWEEP_SEP_LOGS}/_eval.csv", index = False)
    pd.concat(by_material, ignore_index = True).to_csv(f"{SWEEP_SEP_LOGS}/_eval_by_material.csv", index = False)
