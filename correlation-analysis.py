import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ======== ここだけ自分の環境に合わせて書き換える場所 ========
csv_path = "C:/Users/mmura/OneDrive/Desktop/2025学会発表用/コード/correlation-analysis/src/corel_practice.csv"
xcol = "x"
ycol = "y"
# ===============================================================

def load_data(csv_path: str, xcol: str, ycol: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)   # CSV読み込み
    if xcol not in df.columns or ycol not in df.columns:
        raise ValueError(f"指定列が見つかりません。CSVの列: {list(df.columns)}, xcol={xcol}, ycol={ycol}")

    df = df.copy()
    df[xcol] = pd.to_numeric(df[xcol], errors="coerce")
    df[ycol] = pd.to_numeric(df[ycol], errors="coerce")

    df = df[[xcol, ycol]].dropna()
    if df.empty:
        raise ValueError("有効なデータがありません（数値化後にすべて欠損）")
    return df


def compute_stats(df: pd.DataFrame, xcol: str, ycol: str):
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()

    r = float(np.corrcoef(x, y)[0, 1])
    a, b = np.polyfit(x, y, 1)

    x_med = float(np.median(x))
    y_med = float(np.median(y))

    return a, b, r, x_med, y_med


def plot_scatter_with_regression(df: pd.DataFrame, xcol: str, ycol: str, a: float, b: float):
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()

    plt.figure()
    plt.scatter(x, y, alpha=0.8)

    xs = np.linspace(np.min(x), np.max(x), 200)
    ys = a * xs + b
    plt.plot(xs, ys, linewidth=2)

    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(f"{xcol} vs {ycol}")

    eq = f"y = {a:.4f} x + {b:.4f}"
    plt.annotate(eq, xy=(0.05, 0.95), xycoords="axes fraction", va="top")

    plt.tight_layout()
    plt.show()


def main():
    print("=== CSV読み込み中 ===")
    print(f"ファイル: {csv_path}")

    df = load_data(csv_path, xcol, ycol)
    a, b, r, x_med, y_med = compute_stats(df, xcol, ycol)

    print("=== 相関評価結果 ===")
    print(f"データ数 n = {len(df)}")
    print(f"回帰式: y = {a:.6f} x + {b:.6f}")
    print(f"相関係数 r = {r:.6f}")
    print(f"{xcol} の中央値 = {x_med:.3f}")
    print(f"{ycol} の中央値 = {y_med:.3f}")

    plot_scatter_with_regression(df, xcol, ycol, a, b)


if __name__ == "__main__":
    main()
