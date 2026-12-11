import pandas as pd
import matplotlib.pyplot as plt

# 1行目のCONFIG設定行をスキップして、2行目をヘッダーとしてCSVを読み込む
df = pd.read_csv('claude_results_toy_9.csv', skiprows=1)
# df = pd.read_csv('results_diabetes_3.csv', skiprows=1)
# df = pd.read_csv('results_wine_2.csv', skiprows=1)

# x軸のデータ（1列目: 'epoch'）を取得
x = df['epoch']

# mode選択
mode = "4" # "4" , "3" , "2"

# y軸の範囲を設定
lim_y = True
y_bottom = -12
y_top = -5

# グラフを描画するための設定 (3つのalphaについてループで処理)
alpha_values = [0.5, 1.0, 2.0]

# グラフの描画設定
linewidth = 5
labelsize = 20

for i, alpha in enumerate(alpha_values):
    # 各alphaに対応する列のインデックスを計算
    # i=0 (alpha=0.5): 列1, 2, 3 (0始まりのインデックスを使用)
    # i=1 (alpha=1.0): 列4, 5, 6
    # i=2 (alpha=2.0): 列7, 8, 9
    col_start = i * 4 + 1
    col_end = col_start + 4
    
    if mode == "4":
        line_style = [ "-.", "--", "-", ":"]
        line_color = ["k", "b", "g", "r"]
        # 描画対象の列名を取得
        y_cols = df.columns[col_start:col_end]

    elif mode == "3":
        line_style = ["--", "-", ":"]
        line_color = ["b", "g", "r"]
        # 描画対象の列名を取得し、'fix' を含む列を除外する
        y_cols = [c for c in df.columns[col_start:col_end] if "fix" not in c]

    else :
        line_style = [ "-.", "-"]
        line_color = ["k", "g"]
        # 抽出したい2つのキーワードを指定（例として "A", "B" にしています）
        keywords = ["_fix", "_1"]
        # 各alphaの範囲の列から、keywordsのいずれかを含む列だけを抽出
        y_cols = [c for c in df.columns[col_start:col_end] if any(k in c for k in keywords)]

    # 新しいキャンバス（画像）を作成
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 対象の3列分、グラフに線を重ねて描画
    for col, lc, ls in zip(y_cols, line_color, line_style):
        ax.plot(x, df[col], label=col, linewidth=linewidth, linestyle=ls, color=lc)
        
    # グラフの体裁を整える
    # ax.set_title(f'alpha={alpha}', fontsize=14, fontname="Meiryo")
    # ax.set_xlabel('Epoch', fontsize=12)
    # ax.set_ylabel('Log-Likelihood', fontsize=12)
    ax.legend(title='Beta condition', fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=labelsize)
    if lim_y == True:
        ax.set_ylim(y_bottom, y_top)
    # ax.grid(True, linestyle='--', alpha=0.7)
    
    # グラフを保存して表示
    filename = f'graph_alpha_{alpha}.svg'
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"{filename} を保存しました。")
    
    plt.show(block=False)

# すべてのグラフを描画した後、ウィンドウが閉じられるまでプログラムを待機させる
plt.show()