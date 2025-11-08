# correlation_plot.py
# 必要ライブラリ: pandas, numpy, scipy, matplotlib
# pip install pandas numpy scipy matplotlib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path

def evaluate_series(a: pd.Series, b: pd.Series, title: str = "A vs B", savepath: str | None = None):
    """
    2本のSeries（同じ長さ・同じ並びを想定）から
    散布図・回帰直線・回帰式・相関係数を描画する。
    """
    df = pd.DataFrame({"A": a, "B": b}).dropna()
    if df.empty:
        raise ValueError("有効なデータがありません（NaN除外後に0件）。")

    x = df["A"].to_numpy()
    y = df["B"].to_numpy()

    # Pearson相関
    r, p = stats.pearsonr(x, y)

    # 単回帰（最小二乗）
    lr = stats.linregress(x, y)
    slope, intercept = lr.slope, lr.intercept

    # 回帰直線用データ
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = slope * x_line + intercept

    # RMSE（参考）
    rmse = np.sqrt(np.mean((y - (slope * x + intercept))**2))

    # 図の描画
    plt.figure(figsize=(6, 5), dpi=120)
    plt.scatter(x, y, alpha=0.8, label="観測値")
    plt.plot(x_line, y_line, linewidth=2, label="回帰直線")
    # 45度の基準線（任意）
    mn, mx = min(x.min(), y.min()), max(x.max(), y.max())
    plt.plot([mn, mx], [mn, mx], linestyle="--", linewidth=1, label="y = x")

    # 注記（回帰式・相関）
    eq = f"y = {slope:.4g}x + {intercept:.4g}"
    stats_text = f"Pearson r = {r:.4f} (p = {p:.2e})\nRMSE = {rmse:.4g}\nN = {len(df)}"
    plt.gca().text(
        0.02, 0.98,
        eq + "\n" + stats_text,
        transform=plt.gca().transAxes,
        va="top", ha="left",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
    )

    plt.title(title)
    plt.xlabel("検査法A")
    plt.ylabel("検査法B")
    plt.legend(loc="best")
    plt.tight_layout()

    if savepath:
        Path(savepath).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(savepath, bbox_inches="tight")
        print(f"図を保存しました: {savepath}")

    plt.show()

    # コンソールにも主要な数値を出力
    print(eq)
    print(f"Pearson r = {r:.6f}, p = {p:.3e}, N = {len(df)}")
    return {
        "slope": slope,
        "intercept": intercept,
        "r": r,
        "p": p,
        "rmse": rmse,
        "n": len(df),
    }

def evaluate_from_csv(csv_path: str, col_a: str, col_b: str, title: str | None = None, savepath: str | None = None):
    """
    CSVファイルから列名を指定して読み込み、上記evaluate_seriesを実行。
    例:
        evaluate_from_csv("data.csv", col_a="MethodA", col_b="MethodB",
                          title="MethodA vs MethodB", savepath="output/corr_plot.png")
    """
    df = pd.read_csv(csv_path)
    if col_a not in df.columns or col_b not in df.columns:
        raise ValueError(f"指定列が見つかりません: {col_a=}, {col_b=}. 取得列: {list(df.columns)}")
    return evaluate_series(df[col_a], df[col_b], title or f"{col_a} vs {col_b}", savepath)

if __name__ == "__main__":
    # --- 使い方例 ---
    # 1) CSVから:
    # evaluate_from_csv("data.csv", "A", "B", title="A vs B", savepath="output/a_vs_b.png")

    # 2) Seriesを直接渡す（s系列での利用想定）:
    # sA = pd.read_csv("data.csv")["A"]
    # sB = pd.read_csv("data.csv")["B"]
    # evaluate_series(sA, sB, title="A vs B (Series)", savepath=None)
    pass