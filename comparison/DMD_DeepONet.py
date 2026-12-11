import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings("ignore")

from utils.Paths import SWEEP_DMD_WEIGHTS, SWEEP_DMD_LOGS, make_dirs
from utils.Metrics import get_all_metrics
from utils.Scenario import ALPHA_MIN, ALPHA_MAX, VAL_ALPHAS, N_VAL_PER_ALPHA, SEED_VAL, make_sols, get_fine_test
from models.DMD_DeepONet import DMD_DeepONet, get_relevant_data


N = 100
log_every = 10

DEFAULTS = dict(lr = 1e-3, hidden = 100, batch = 32, epochs = 600, seed = 1234, k = 30, rank = 10, trunk = 4)

RUNS = [ dict(tag = "base"),
         dict(tag = "lr5e-4", lr = 5e-4),
         dict(tag = "lr2e-3", lr = 2e-3),
         dict(tag = "k10", k = 10, rank = 9),
         dict(tag = "k20", k = 20),
         dict(tag = "k40", k = 40),
         dict(tag = "rank5", rank = 5) ]


def build_tensors(sols, k, rank):
    s = N / 10
    init_all, modes_all, dyn_all, end_all = [], [], [], []
    
    for sol in sols:
        f, modes, dyn = get_relevant_data(sol, k, rank)
        init_all.append(torch.tensor(np.array(f), dtype = torch.float32))
        modes_all.append(torch.tensor(np.array(modes), dtype = torch.float32) * s)
        dyn_all.append(torch.tensor(np.array(dyn), dtype = torch.float32) / s)
        end_all.append(torch.tensor(sol[-1], dtype = torch.float32))
    
    return torch.stack(init_all), torch.stack(modes_all), torch.stack(dyn_all), torch.stack(end_all)

def make_grid(device):
    xx = torch.linspace(0, 1, N)
    gx, gy = torch.meshgrid(xx, xx, indexing = "ij")
    return torch.stack([gx.ravel(), gy.ravel()], dim = 1).to(device)

def predict(model, f, modes, dyn, grid):
    return model(f, modes, dyn, grid).reshape(-1, N, N)

def train(tag, train_sols, val_sols, device, lr, hidden, batch, epochs, seed, k, rank, trunk):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    init_all, modes_all, dyn_all, end_all = build_tensors(train_sols, k, rank)
    train_loader = DataLoader(TensorDataset(init_all, modes_all, dyn_all, end_all), batch_size = batch, shuffle = True)
    
    f_val, modes_val, dyn_val, y_val = [t.to(device) for t in build_tensors(val_sols, k, rank)]
    
    last_path = f"{SWEEP_DMD_WEIGHTS}/{tag}_last.pt"

    
    if os.path.exists(last_path):
        model = DMD_DeepONet.load(last_path, device)
    else:
        model = DMD_DeepONet( branch_dim = [N ** 2, hidden, hidden],
                              modes_dim = [N ** 2, hidden, hidden],
                              dynamics_dim = [k, hidden, hidden],
                              trunk_dim = [2] + [hidden] * trunk ).to(device)
    grid = make_grid(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr = lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience = 20, factor = 0.5, min_lr = 1e-6)
    
    start = 0
    best_val = float("inf")
    log_epochs = []
    train_losses = []
    val_losses = []
    
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location = device)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start = ckpt["epoch"]
        
        log = pd.read_csv(f"{SWEEP_DMD_LOGS}/{tag}.csv")
        log = log[log["Epoch"] <= start]
        log_epochs = log["Epoch"].tolist()
        train_losses = log["Train Loss"].tolist()
        val_losses = log["Val L2"].tolist()
        best_val = min(val_losses)
        print(f"{tag} resuming from epoch {start}")
        
    for epoch in range(start, epochs):
        model.train()
        total = 0.0
        for f, modes, dyn, y in train_loader:
            f, modes, dyn, y = f.to(device), modes.to(device), dyn.to(device), y.to(device)
            
            optimizer.zero_grad()
            loss = ((predict(model, f, modes, dyn, grid) - y) ** 2).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        
        train_loss = total / len(train_loader)
        scheduler.step(train_loss)
        
        if epoch % log_every == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                pred = predict(model, f_val, modes_val, dyn_val, grid)
                val_rel = ((pred - y_val).flatten(1).norm(dim = 1) / y_val.flatten(1).norm(dim = 1)).mean().item()
            
            if val_rel < best_val:
                best_val = val_rel
                model.save(f"{SWEEP_DMD_WEIGHTS}/{tag}_best.pt", epoch + 1, optimizer, scheduler)
            
            model.save(last_path, epoch + 1, optimizer, scheduler)
            
            log_epochs.append(epoch + 1)
            train_losses.append(train_loss)
            val_losses.append(val_rel)
            pd.DataFrame({"Epoch": log_epochs, "Train Loss": train_losses, "Val L2": val_losses}).to_csv(f"{SWEEP_DMD_LOGS}/{tag}.csv", index = False)
            print(f"[{tag}] epoch {epoch + 1}/{epochs} - train {train_loss:.4e} - val L2 {val_rel:.4e}")

    model.save(f"{SWEEP_DMD_WEIGHTS}/{tag}_final.pt", epochs, optimizer, scheduler)

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    make_dirs()
    
    pending = []
    for run in RUNS:
        if not os.path.exists(f"{SWEEP_DMD_WEIGHTS}/{run['tag']}_final.pt"):
            pending.append(run["tag"])
    
    
    if len(pending) > 0:
        print("Generating dataset")
        np.random.seed(0)
        rng = np.random.default_rng(0)
        train_alphas = np.exp(rng.uniform(np.log(ALPHA_MIN), np.log(ALPHA_MAX), 40))
        
        train_sols = []
        for a in train_alphas:
            train_sols += make_sols(N, float(a), 25)
        
        val_sols = []
        for i, a in enumerate(VAL_ALPHAS):
            val_sols += make_sols(N, float(a), N_VAL_PER_ALPHA, SEED_VAL + i)
    
    refs = get_fine_test()
    test_sols = [sol for name, T0, sol in refs]
    grid = make_grid(device)
    
    summary = []
    by_material = []
    for run in RUNS:
        cfg = dict(DEFAULTS)
        cfg.update({key: v for key, v in run.items() if key != "tag"})
        tag = run["tag"]
        

        if not os.path.exists(f"{SWEEP_DMD_WEIGHTS}/{tag}_final.pt"):
            print(f"\n=== {tag} ===")
            train(tag, train_sols, val_sols, device, **cfg)
        
        path = f"{SWEEP_DMD_WEIGHTS}/{tag}_best.pt"
        model = DMD_DeepONet.load(path, device)
        f, modes, dyn, y = [t.to(device) for t in build_tensors(test_sols, cfg["k"], cfg["rank"])]
        with torch.no_grad():
            pred = predict(model, f, modes, dyn, grid)
        
        rows = []
        for i, (name, T0, sol) in enumerate(refs):
            m = get_all_metrics(pred[i], y[i], "x", u_max = T0)
            rows.append({"material": name, "L2": m["L2_x"], "MSE": m["MSE_x"], "Emax": m["Emax_x"]})
        df = pd.DataFrame(rows)
        
        row = {"config": tag}
        row.update(df[["L2", "MSE", "Emax"]].mean().to_dict())
        summary.append(row)
        
        per = df.groupby("material")[["L2", "MSE", "Emax"]].mean()
        per.insert(0, "config", tag)
        by_material.append(per.reset_index())
        print(f"{tag}: L2 {row['L2']:.4f} - MSE {row['MSE']:.3e} - Emax {row['Emax']:.3e}")
    
    pd.DataFrame(summary).to_csv(f"{SWEEP_DMD_LOGS}/_eval.csv", index = False)
    pd.concat(by_material, ignore_index = True).to_csv(f"{SWEEP_DMD_LOGS}/_eval_by_material.csv", index = False)