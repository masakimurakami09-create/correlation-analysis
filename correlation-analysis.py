# filename: evaluate_correlation.py
# usage:
#   python evaluate_correlation.py --csv data.csv --xcol x --ycol y
#   # 列名が違う場合は --xcol, --ycol を調整してください

import argparse
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_data(csv_path: str, xcol: str, ycol: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if xcol not in df.columns or ycol not in df.columns:
        raise ValueError(f"指定列が見つかりません。CSVの列: {list(df.columns)}, xcol={xcol}, ycol={ycol}")
    # 数値化（文字列混在に備える）＆ 欠損除去
    df = df.copy()
    df[xcol] = pd.to_numeric(df[xcol], errors="coerce")
    df[ycol] = pd.to_numeric(df[ycol], errors="coerce")
    df = df[[xcol, ycol]].dropna()
    if df.empty:
        raise ValueError("有効なデータがありません（数値化後に全て欠損となりました）。")
    return df

def compute_stats(df: pd.DataFrame, xcol: str, ycol: str):
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()

    # 相関係数（Pearson）
    r = float(np.corrcoef(x, y)[0, 1])

    # 単回帰（最小二乗：y = a*x + b）
    a, b = np.polyfit(x, y, 1)  # 傾きa, 切片b

    # 中央値
    x_med = float(np.median(x))
    y_med = float(np.median(y))

    return a, b, r, x_med, y_med

def plot_scatter_with_regression(df: pd.DataFrame, xcol: str, ycol: str, a: float, b: float, title: str = None, save_path: str = None):
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()

    plt.figure()  # サブプロットは使わず単独プロット
    plt.scatter(x, y, alpha=0.8)
    # 回帰直線
    xs = np.linspace(np.min(x), np.max(x), 200)
    ys = a * xs + b
    plt.plot(xs, ys, linewidth=2)

    plt.xlabel(xcol)
    plt.ylabel(ycol)
    if title:
        plt.title(title)

    # 図中に回帰式を注記
    eq = f"y = {a:.4f} x + {b:.4f}"
    plt.annotate(eq, xy=(0.05, 0.95), xycoords='axes fraction', va='top')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="CSVからx,yの相関を評価（散布図＋回帰＋相関係数＋中央値）")
    parser.add_argument("--csv", required=True, help="CSVファイルパス")
    parser.add_argument("--xcol", default="x", help="x列名（デフォルト: x）")
    parser.add_argument("--ycol", default="y", help="y列名（デフォルト: y）")
    parser.add_argument("--savefig", default=None, help="図の保存先（例: output.png）。指定しなければ保存しません。")
    args = parser.parse_args()

    try:
        df = load_data(args.csv, args.xcol, args.ycol)
        a, b, r, x_med, y_med = compute_stats(df, args.xcol, args.ycol)

        # 結果の表示
        print("=== 相関評価結果 ===")
        print(f"対象データ数 n = {len(df)}")
        print(f"回帰式: y = {a:.6f} x + {b:.6f}")
        print(f"相関係数 (Pearson r): {r:.6f}")
        print(f"{args.xcol} の中央値: {x_med:.6f}")
        print(f"{args.ycol} の中央値: {y_med:.6f}")

        title = f"{args.xcol} vs {args.ycol}  |  r={r:.3f}"
        plot_scatter_with_regression(df, args.xcol, args.ycol, a, b, title=title, save_path=args.savefig)

    except Exception as e:
        print(f"[エラー] {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
