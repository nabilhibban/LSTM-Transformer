import argparse
import math
import os
import random
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import HybridLSTMTransformer, ModelGRU, ModelLSTM, ModelTransformer

PRICE_COLS = ["close_BBCA", "close_BBNI", "close_BBRI", "close_BMRI"]
STOCK_NAMES = ["BBCA", "BBNI", "BBRI", "BMRI"]


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_data_quality_checks(df: pd.DataFrame, price_cols: list[str]) -> None:
    """Verify chronological order, missing values, duplicates, gaps, and >5 std outliers."""
    print("=== DATA QUALITY & PREPROCESSING CHECKS ===")
    ts_col = "local_dt" if "local_dt" in df.columns else None
    if ts_col:
        t = pd.to_datetime(df[ts_col])
        print(f"Total rows: {len(df)} | Monotonic increasing: {t.is_monotonic_increasing}")
        print(f"Duplicate timestamps: {t.duplicated().sum()}")
        intervals = t.diff().dt.total_seconds() / 60.0
        gaps = intervals > 1
        print(f"Time gaps > 1 min: {gaps.sum()}")
        print(intervals[gaps].describe())
    else:
        gaps = pd.Series(False, index=df.index)

    print("Missing values per column:\n", df[price_cols].isna().sum())

    diffs = df[price_cols].diff()
    for col in price_cols:
        z_score = (diffs[col] - diffs[col].mean()) / diffs[col].std()
        sq_diff_total = (diffs[col] ** 2).sum()
        sq_diff_gap = (diffs[col] ** 2)[gaps].sum() if gaps.any() else 0.0
        gap_share = round((sq_diff_gap / sq_diff_total) * 100, 1) if sq_diff_total > 0 else 0.0
        print(
            f"{col} | |z|>5: {(z_score.abs() > 5).sum()} | "
            f"Max jump: {diffs[col].max():.2f} | Max drop: {diffs[col].min():.2f} | "
            f"Post-gap squared change share: {gap_share}%"
        )
    print("=" * 45 + "\n")


def create_sequences(
    delta_scaled: np.ndarray,
    raw_prices: np.ndarray,
    timestamps: np.ndarray,
    window_size: int,
):
    """Build rolling input windows and corresponding targets for one-step-ahead forecasting."""
    X_list, Y_delta_list, P_last_list, P_true_list, time_list = [], [], [], [], []
    for i in range(len(delta_scaled) - window_size):
        X_list.append(delta_scaled[i : i + window_size])
        Y_delta_list.append(delta_scaled[i + window_size])
        P_last_list.append(raw_prices[i + window_size])
        P_true_list.append(raw_prices[i + window_size + 1])
        time_list.append(timestamps[i + window_size + 1])

    return (
        np.array(X_list, dtype=np.float32),
        np.array(Y_delta_list, dtype=np.float32),
        np.array(P_last_list, dtype=np.float32),
        np.array(P_true_list, dtype=np.float32),
        np.array(time_list),
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    epochs: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
) -> nn.Module:
    """Train a forecasting model using AdamW and MSE loss."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        model.train()
        for X_b, Y_b in train_loader:
            optimizer.zero_grad()
            preds = model(X_b)
            loss = criterion(preds, Y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
    return model


def save_evaluation_report(
    results: dict,
    naive_metrics: dict,
    stock_names: list[str],
    output_dir: Path,
) -> None:
    """Save formatted evaluation metrics (RMSE, MAE, Pearson r, and relative differences)."""
    lines = [
        "=" * 76,
        "STOCK PRICE FORECASTING EVALUATION RESULTS (TEST SET - IDR SCALE)",
        "METHOD: DELTA-RESIDUAL FORECASTING",
        "=" * 76,
    ]

    for metric in ["RMSE", "MAE", "Pearson_r"]:
        lines.append(f"\n--- TABLE: {metric} ---")
        header = f"{'Stock':<8} | {'Naive':<10} | {'LSTM':<10} | {'GRU':<10} | {'Transformer':<12} | {'Hybrid':<10}"
        lines.append(header)
        lines.append("-" * 76)
        for stock in stock_names:
            naive_val = f"{naive_metrics[stock][metric]:.4f}" if metric in naive_metrics[stock] else "N/A"
            v_lstm = f"{results['LSTM'][stock][metric]:.4f}"
            v_gru = f"{results['GRU'][stock][metric]:.4f}"
            v_trans = f"{results['Transformer'][stock][metric]:.4f}"
            v_hyb = f"{results['LSTM-Transformer'][stock][metric]:.4f}"
            lines.append(f"{stock:<8} | {naive_val:<10} | {v_lstm:<10} | {v_gru:<10} | {v_trans:<12} | {v_hyb:<10}")

    report_text = "\n".join(lines)
    print("\n" + report_text)

    report_path = output_dir / "evaluation_results.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nSaved evaluation report to: {report_path}")


def plot_predictions(
    timestamps: np.ndarray,
    true_prices: np.ndarray,
    predictions: dict[str, np.ndarray],
    stock_names: list[str],
    output_dir: Path,
) -> None:
    """Generate and save actual vs. predicted price comparison plots across all stocks."""
    n_stocks = len(stock_names)
    fig, axes = plt.subplots(nrows=n_stocks, ncols=1, figsize=(14, 14), sharex=True, dpi=150)

    colors = {
        "Actual": "#1f77b4",
        "LSTM": "#2ca02c",
        "GRU": "#9467bd",
        "Transformer": "#ff7f0e",
        "LSTM-Transformer": "#d62728",
    }

    for i, stock in enumerate(stock_names):
        ax = axes[i]
        ax.plot(timestamps, true_prices[:, i], label="Actual", color=colors["Actual"], linewidth=1.5, alpha=0.9)
        ax.plot(timestamps, predictions["LSTM"][:, i], label="LSTM", color=colors["LSTM"], linewidth=1.0, linestyle="--", alpha=0.75)
        ax.plot(timestamps, predictions["GRU"][:, i], label="GRU", color=colors["GRU"], linewidth=1.0, linestyle=":", alpha=0.75)
        ax.plot(timestamps, predictions["Transformer"][:, i], label="Transformer", color=colors["Transformer"], linewidth=1.1, alpha=0.8)
        ax.plot(timestamps, predictions["LSTM-Transformer"][:, i], label="LSTM-Transformer", color=colors["LSTM-Transformer"], linewidth=1.3, alpha=0.95)

        ax.set_title(stock, fontsize=12, fontweight="bold", pad=6)
        ax.set_ylabel("Price (IDR)", fontsize=10)
        ax.legend(loc="upper right", frameon=True, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.3)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=0, ha="center")
    plt.tight_layout()

    fig_path = output_dir / "actual_vs_predicted_models.png"
    plt.savefig(fig_path, format="png", dpi=150)
    plt.close(fig)
    print(f"Saved prediction plot to: {fig_path}")


def run_robustness_test(
    delta_scaled: np.ndarray,
    raw_prices: np.ndarray,
    timestamps: np.ndarray,
    scaler_delta: StandardScaler,
    output_dir: Path,
    windows: list[int] = [15, 30, 60],
    seeds: list[int] = [42, 123, 999],
    epochs: int = 8,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Evaluate Hybrid LSTM-Transformer sensitivity across input window lengths and random seeds."""
    print("\n=== RUNNING ROBUSTNESS TEST (WINDOW LENGTHS & SEEDS) ===")
    n_stocks = raw_prices.shape[1]
    robustness_records = []

    for win in windows:
        X_w, Y_w, P_last_w, P_true_w, _ = create_sequences(delta_scaled, raw_prices, timestamps, win)
        split_idx = int(len(X_w) * 0.9)

        train_loader = DataLoader(
            TensorDataset(torch.tensor(X_w[:split_idx]), torch.tensor(Y_w[:split_idx])),
            batch_size=batch_size,
            shuffle=True,
        )
        X_test_t = torch.tensor(X_w[split_idx:])
        P_last_test = P_last_w[split_idx:]
        P_true_test = P_true_w[split_idx:]

        seed_rmses = []
        for sd in seeds:
            set_seed(sd)
            model = HybridLSTMTransformer(num_features=n_stocks)
            model = train_model(model, train_loader, epochs=epochs)

            model.eval()
            with torch.no_grad():
                pred_delta = scaler_delta.inverse_transform(model(X_test_t).numpy())
            pred_price = P_last_test + pred_delta

            mean_rmse_4banks = np.mean(
                [math.sqrt(mean_squared_error(P_true_test[:, i], pred_price[:, i])) for i in range(n_stocks)]
            )
            seed_rmses.append(mean_rmse_4banks)

        mean_val = float(np.mean(seed_rmses))
        std_val = float(np.std(seed_rmses))
        robustness_records.append({"Window (Minutes)": win, "Mean RMSE": mean_val, "Std. Dev.": std_val})
        print(f"Window {win:02d} min | Mean RMSE: {mean_val:.4f} | Std. Dev.: {std_val:.4f}")

    df_robust = pd.DataFrame(robustness_records)
    robust_path = output_dir / "robustness_results.csv"
    df_robust.to_csv(robust_path, index=False)
    print(f"Saved robustness summary to: {robust_path}")
    return df_robust


def main():
    parser = argparse.ArgumentParser(description="One-Minute Stock Price Forecasting with Deep Learning")
    parser.add_argument("--data_path", type=str, default="data/merged_4banks_1min.csv", help="Path to CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to save outputs")
    parser.add_argument("--window", type=int, default=30, help="Rolling input window size in minutes")
    parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data & Run Quality Checks
    df = pd.read_csv(args.data_path)
    run_data_quality_checks(df, PRICE_COLS)

    time_col = next(
        (c for c in ["local_dt", "timestamp", "datetime", "date", "time", "Timestamp", "Datetime", "Date"] if c in df.columns),
        None,
    )
    if time_col is not None:
        df["parsed_dt"] = pd.to_datetime(df[time_col])
    else:
        df["parsed_dt"] = pd.date_range(start="2026-07-17", periods=len(df), freq="1min")

    raw_prices = df[PRICE_COLS].values.astype(np.float32)
    timestamps = df["parsed_dt"].values

    # 2. Compute Price Differences & Fit Scaler on First 70% (Prevent Data Leakage)
    delta_prices = np.diff(raw_prices, axis=0)
    train_limit = int(len(delta_prices) * 0.7)

    scaler_delta = StandardScaler()
    scaler_delta.fit(delta_prices[:train_limit])
    delta_scaled = scaler_delta.transform(delta_prices)

    # 3. Sequence Generation & Chronological 90/10 Split
    X_all, Y_all, P_last_all, P_true_all, Time_all = create_sequences(
        delta_scaled, raw_prices, timestamps, args.window
    )
    idx_split = int(len(X_all) * 0.9)

    X_train, Y_train = X_all[:idx_split], Y_all[:idx_split]
    X_test = X_all[idx_split:]
    P_last_test = P_last_all[idx_split:]
    P_true_test = P_true_all[idx_split:]
    Time_test = Time_all[idx_split:]

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    X_test_tensor = torch.tensor(X_test)

    # 4. Naive Baseline Evaluation
    naive_metrics = {}
    for i, stock in enumerate(STOCK_NAMES):
        naive_metrics[stock] = {
            "RMSE": math.sqrt(mean_squared_error(P_true_test[:, i], P_last_test[:, i])),
            "MAE": mean_absolute_error(P_true_test[:, i], P_last_test[:, i]),
        }

    # 5. Train & Evaluate Deep Learning Models
    num_features = len(PRICE_COLS)
    models = {
        "LSTM": ModelLSTM(num_features=num_features),
        "GRU": ModelGRU(num_features=num_features),
        "Transformer": ModelTransformer(num_features=num_features),
        "LSTM-Transformer": HybridLSTMTransformer(num_features=num_features),
    }

    results = {}
    predictions_all = {}

    for name, model in models.items():
        print(f">> Training {name}...")
        set_seed(args.seed)
        model = train_model(model, train_loader, epochs=args.epochs)

        model.eval()
        with torch.no_grad():
            pred_delta_scaled = model(X_test_tensor).numpy()

        pred_delta_idr = scaler_delta.inverse_transform(pred_delta_scaled)
        pred_prices = P_last_test + pred_delta_idr
        predictions_all[name] = pred_prices

        stock_report = {}
        for i, stock in enumerate(STOCK_NAMES):
            actual = P_true_test[:, i]
            predicted = pred_prices[:, i]
            r_val, _ = pearsonr(actual, predicted)
            stock_report[stock] = {
                "RMSE": math.sqrt(mean_squared_error(actual, predicted)),
                "MAE": mean_absolute_error(actual, predicted),
                "Pearson_r": r_val,
            }
        results[name] = stock_report

    # 6. Export Tables, Visuals, and Robustness Results
    save_evaluation_report(results, naive_metrics, STOCK_NAMES, output_dir)
    plot_predictions(Time_test, P_true_test, predictions_all, STOCK_NAMES, output_dir)
    run_robustness_test(
        delta_scaled,
        raw_prices,
        timestamps,
        scaler_delta,
        output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
