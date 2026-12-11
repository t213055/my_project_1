# 最急上昇法と Adam の違い

DBRBM の学習（対数尤度の最大化）を例に、**最急上昇法**（`optimizer: "sgd"`）と **Adam**（`optimizer: "adam"`）の違いを数式で整理する。

> VS Code では `Ctrl+Shift+V`（Markdown プレビュー）で数式が表示される。

---

## 0. 記号と前提

| 記号 | 意味 |
|---|---|
| $\theta = (\boldsymbol b, \boldsymbol c, W)$ | パラメータ（可視バイアス・隠れバイアス・重み） |
| $\mathcal L(\theta)$ | 対数尤度（**最大化**したい） |
| $t = 1, 2, \dots$ | 更新回数 |
| $g_t = \nabla_\theta \mathcal L(\theta_{t-1})$ | $t$ 回目の更新で使う勾配 |
| $\eta$ | 学習率（コードの `lerning_rate`） |

DBRBM の勾配は、どちらの手法でも共通で、

$$
\frac{\partial \mathcal L}{\partial b_i} = \langle v_i\rangle_{\text{data}} - \langle v_i\rangle_{\text{model}},\quad
\frac{\partial \mathcal L}{\partial c_j} = \langle h_j\rangle_{\text{data}} - \langle h_j\rangle_{\text{model}},\quad
\frac{\partial \mathcal L}{\partial W_{ij}} = \langle v_i h_j\rangle_{\text{data}} - \langle v_i h_j\rangle_{\text{model}}
$$

である（コードの `db, dc, dw`）。

**重要：最急上昇法と Adam の違いは「勾配の計算方法」ではなく「勾配を使ってパラメータをどう動かすか」だけ。** 勾配 $g_t$ を exact で計算するか CD 法で近似するかは、どちらの手法とも組み合わせられる。

以下、ベクトルの積・割り算・平方根・2乗は**すべて成分ごと**に行う。

---

## 1. 最急上昇法

### 1.1 更新式

$$
\boxed{\;\theta_t = \theta_{t-1} + \eta\, g_t\;}
$$

成分ごとに書くと $\theta_{t,i} = \theta_{t-1,i} + \eta\, g_{t,i}$。すべてのパラメータに**同じ学習率** $\eta$ を掛けて、勾配の方向へ動かす。

### 1.2 なぜ「勾配の方向」なのか

$\mathcal L$ を現在の点のまわりで1次近似すると

$$
\mathcal L(\theta + \Delta) \approx \mathcal L(\theta) + g^\top \Delta .
$$

「歩幅 $\|\Delta\|_2 \le \epsilon$ の中で $\mathcal L$ を最も増やす $\Delta$」を求めると、コーシー・シュワルツの不等式 $g^\top\Delta \le \|g\|_2\|\Delta\|_2$ より、等号が成り立つのは

$$
\Delta = \epsilon \,\frac{g}{\|g\|_2}
$$

のとき。つまり勾配の向きが「最も急に上る方向」であり、これが名前の由来。

### 1.3 性質

- **1回の移動量は勾配の大きさに比例する**：$|\Delta\theta_i| = \eta\,|g_i|$
  - 勾配が大きいパラメータは大きく動き、勾配が小さいパラメータはほとんど動かない。
- **平らな領域で遅くなる**：重みがほぼ 0 の付近や、$\tanh$ が飽和する領域では $|g|$ が小さく、学習がなかなか進まない。
- **パラメータ間でスケールが違うと苦しい**：ある方向は急で別の方向は緩やかな地形では、$\eta$ を急な方向に合わせると緩やかな方向が進まず、緩やかな方向に合わせると急な方向で振動・発散する。

---

## 2. Adam

Adam（Adaptive Moment Estimation, Kingma & Ba, 2015）は、最急上昇法に次の2つを加えたもの。

1. **勾配の移動平均（1次モーメント）**：向きを過去の勾配で平滑化する（モーメンタム）
2. **勾配の2乗の移動平均（2次モーメント）**：その大きさで割り、**パラメータごとに歩幅を自動調整する**

### 2.1 更新式

初期値は $m_0 = 0,\ v_0 = 0$。各ステップ $t$ で：

$$
\begin{aligned}
m_t &= \beta_1\, m_{t-1} + (1-\beta_1)\, g_t &&\text{(1次モーメント)}\\[2pt]
v_t &= \beta_2\, v_{t-1} + (1-\beta_2)\, g_t^{\,2} &&\text{(2次モーメント)}\\[2pt]
\hat m_t &= \frac{m_t}{1-\beta_1^{\,t}},\qquad
\hat v_t = \frac{v_t}{1-\beta_2^{\,t}} &&\text{(バイアス補正)}\\[2pt]
\theta_t &= \theta_{t-1} + \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon} &&\text{(更新)}
\end{aligned}
$$

標準値は $\beta_1 = 0.9,\ \beta_2 = 0.999,\ \varepsilon = 10^{-8}$（コードの `adam_beta1, adam_beta2, adam_eps`）。

**最急上昇法と比べると、更新式の $g_t$ が $\hat m_t / (\sqrt{\hat v_t}+\varepsilon)$ に置き換わっただけ**。以下、それぞれの部品の意味を見ていく。

### 2.2 $m_t$：勾配の指数移動平均

漸化式を展開すると

$$
m_t = (1-\beta_1)\sum_{k=1}^{t} \beta_1^{\,t-k}\, g_k .
$$

過去の勾配の重み付き平均で、古い勾配ほど $\beta_1$ 倍ずつ重みが減る。目安として「直近 $1/(1-\beta_1)$ ステップ分の平均」と考えてよい（$\beta_1=0.9$ なら約10ステップ）。

- 毎回向きが揃っている成分は、平均しても大きいまま。
- 毎回向きが反転する（振動する）成分は、平均すると打ち消し合って小さくなる。

→ ノイズや振動を抑え、一貫した方向に進みやすくする（**モーメンタム**）。

### 2.3 $v_t$：勾配の2乗の指数移動平均

同様に

$$
v_t = (1-\beta_2)\sum_{k=1}^{t} \beta_2^{\,t-k}\, g_k^{\,2}
$$

で、$g^2$ の平均、つまり**そのパラメータの勾配の典型的な大きさの2乗**を表す。$\beta_2 = 0.999$ なら約1000ステップ分の平均で、ゆっくり変化する。

### 2.4 バイアス補正 $\hat m_t, \hat v_t$

$m_0 = v_0 = 0$ から始めるので、学習初期の $m_t, v_t$ は 0 側に引っ張られて小さすぎる。勾配の分布が時間によらず一定だと仮定すると

$$
\mathbb E[m_t] = \mathbb E[g]\,(1-\beta_1)\sum_{k=1}^{t}\beta_1^{\,t-k} = \mathbb E[g]\,(1-\beta_1^{\,t})
$$

（等比級数の和 $\sum_{k=1}^{t}\beta_1^{t-k} = \frac{1-\beta_1^t}{1-\beta_1}$ を使った）。したがって $1-\beta_1^{\,t}$ で割れば $\mathbb E[\hat m_t] = \mathbb E[g]$ となり、偏りが消える。$v_t$ も同様。

- 例：$t=1$ では $\hat m_1 = g_1,\ \hat v_1 = g_1^2$（補正なしだと $m_1 = 0.1\,g_1$、$v_1 = 0.001\,g_1^2$）。
- $t$ が大きくなると $\beta^t \to 0$ で補正は効かなくなる。ただし $\beta_2 = 0.999$ では $1-0.999^{100} \approx 0.095$ なので、**100回の更新ではまだ約10倍の補正がかかっている**。

### 2.5 更新量 $\hat m_t / \sqrt{\hat v_t}$ の意味

成分 $i$ の更新量は

$$
\Delta\theta_{t,i} = \eta\,\frac{\hat m_{t,i}}{\sqrt{\hat v_{t,i}}+\varepsilon}
\;\approx\; \eta\,\frac{\text{(勾配の平均)}}{\sqrt{\text{(勾配の2乗の平均)}}} .
$$

ここから次の3つの重要な性質が出る。

**(a) 勾配のスケールに依存しない**

勾配が全部 $k$ 倍（$k>0$）になっても、$\hat m \to k\hat m,\ \sqrt{\hat v} \to k\sqrt{\hat v}$ なので比は変わらない（$\varepsilon$ を無視した場合）。
→ **勾配が小さいパラメータも大きいパラメータも、同程度の歩幅で動く。**

**(b) 1回の歩幅はおおよそ $\eta$ 程度に収まる**

コーシー・シュワルツ（あるいはジェンセン）の不等式より、平均の2乗は2乗の平均以下：$\hat m^2 \lesssim \hat v$。よって多くの場合 $|\Delta\theta_i| \lesssim \eta$ となる（原論文では、最悪ケースでも $\eta(1-\beta_1)/\sqrt{1-\beta_2} \approx 3.2\,\eta$ 程度と評価されている）。
→ **Adam の学習率 $\eta$ は「1回にパラメータを動かす距離」の目安**になる。一方、最急上昇法の $\eta$ は「勾配に掛ける倍率」であり、意味がまったく違う。

**(c) 信号対雑音比（SN比）による自動調整**

$\hat m/\sqrt{\hat v} \approx \mathbb E[g]/\sqrt{\mathbb E[g^2]}$ は、

- 勾配が毎回同じ向き・同じ大きさ（ノイズなし）→ 比は $\approx \pm 1$ → 歩幅 $\approx \eta$
- 勾配の向きがばらつく（ノイズ大、または最適点の近くで振動）→ 比は小さい → 歩幅も小さい

という形で、**「確信が持てる方向には大きく、迷っている方向には小さく」**進む。

### 2.6 特別な場合：符号勾配法

$t=1$ のとき（または $\beta_1=\beta_2=0$ のとき）、$\hat m = g,\ \hat v = g^2$ なので

$$
\Delta\theta = \eta\,\frac{g}{|g|+\varepsilon} \approx \eta\,\operatorname{sign}(g).
$$

つまり Adam は「**勾配の符号だけを見て、全パラメータを同じ幅 $\eta$ だけ動かす**」方法を、移動平均で滑らかにしたものと見なせる。最急上昇法が勾配の**大きさ**をそのまま使うのとは対照的。

### 2.7 前処理（preconditioning）としての見方

$D_t = \operatorname{diag}\!\left(\sqrt{\hat v_t}+\varepsilon\right)$ とおくと

$$
\theta_t = \theta_{t-1} + \eta\, D_t^{-1}\,\hat m_t .
$$

最急上昇法 $\theta_t = \theta_{t-1} + \eta\,g_t$ と比べると、Adam は「**パラメータごとに学習率を $\eta/(\sqrt{\hat v_i}+\varepsilon)$ に変えた最急上昇法（＋モーメンタム）**」と解釈できる。勾配が典型的に大きいパラメータは実効学習率が小さく、小さいパラメータは大きくなる。

---

## 3. 数値例：スケールの違う2つのパラメータ

勾配が $g = (10,\ 0.01)$ で、毎ステップほぼ一定とする。$\eta = 0.01$。

| | パラメータ1（$g=10$） | パラメータ2（$g=0.01$） |
|---|---|---|
| 最急上昇法の1回の移動量 $\eta g$ | $0.1$ | $0.0001$ |
| Adam の1回の移動量（$t=1$）$\eta\,\mathrm{sign}(g)$ | $0.01$ | $0.01$ |

- 最急上昇法では、パラメータ2はパラメータ1の **1/1000** しか動かない。パラメータ2を十分動かそうと $\eta$ を上げると、パラメータ1が大きく動きすぎて発散しうる。
- Adam では両方とも約 $\eta$ ずつ動く。

---

## 4. まとめ：比較表

| | 最急上昇法 | Adam |
|---|---|---|
| 更新式 | $\theta \mathrel{+}= \eta\,g$ | $\theta \mathrel{+}= \eta\,\hat m/(\sqrt{\hat v}+\varepsilon)$ |
| 1回の移動量 | $\eta\,\lvert g\rvert$（勾配の大きさに比例） | おおよそ $\eta$ 以下（勾配のスケールにほぼ依存しない） |
| 学習率の意味 | 勾配に掛ける倍率 | 1回に動く距離の目安 |
| パラメータごとの調整 | なし（全パラメータ共通の $\eta$） | あり（$\eta/\sqrt{\hat v_i}$） |
| 過去の勾配の利用 | なし | あり（$m$：向き、$v$：大きさ） |
| 平らな領域（$\lvert g\rvert$ 小） | 遅い | $\lvert g\rvert$ が小さくても一定幅で進む |
| 追加のハイパーパラメータ | なし | $\beta_1, \beta_2, \varepsilon$ |
| 追加のメモリ | なし | パラメータと同じサイズの $m, v$ |
| 理論的な収束保証 | 凸なら適切な $\eta$ で収束 | 一般には保証されない例がある（Reddi et al., 2018） |

---

## 5. 今回の DBRBM 実験との関係

今回の実験（gradient_method = exact、100 trials 平均）の結果は、上の理論でおおむね説明できる。

### 5.1 同じ学習率でも Adam の方が速く上がった

| 学習率 | optimizer | α=0.5 | α=1.0 | α=2.0 |
|---|---|---|---|---|
| 0.01 | sgd | −7.13 | −5.84 | −4.79 |
| 0.01 | adam | −6.38 | −5.25 | −4.16 |
| 0.001 | sgd | −10.30 | −9.10 | −7.63 |
| 0.001 | adam | −9.10 | −7.36 | −5.59 |

（β_max 条件、100 epoch 目の対数尤度）

- 最急上昇法の移動量は $\eta|g|$ で、DBRBM の勾配の各成分は「データ期待値 − モデル期待値」の差なので 1 より十分小さいことが多い。すると $\eta|g| \ll \eta$ となり、**Adam（移動量 ≈ $\eta$）より遅くなる**。性質 2.5 (b) の通り。
- 特に $\eta = 0.001$ の sgd は、初期値（約 −11）からほとんど上がっていない。

### 5.2 Adam では初期値（β 条件）による差が小さくなった

β_max と他条件の最良値の差（100 epoch 目）は、$\eta=0.001$・α=2.0 で sgd が +1.82、adam が +0.01 だった。

- 重みを小さく初期化した条件（`_/4`）は、$W \approx 0$ の付近で勾配が小さくなりやすい。最急上昇法ではそのまま遅いが、Adam は勾配の大きさで割るので（性質 2.5 (a)）、**勾配が小さくても同じ幅で進み、すぐ追いつく**。
- 重みを大きく初期化した条件（`_4`）も、$\tanh$ の飽和で勾配が小さくなる領域から、Adam の方が早く抜け出せる。

→ **Adam は「初期値の違いによる学習速度の差」を打ち消す方向に働く。** 「初期値の良し悪しを比べたい」実験では、最急上昇法の方が差が見えやすい。

### 5.3 exact 勾配と Adam の組み合わせについて

- exact はフルバッチなので **1 epoch = 1 回の更新**、100 epoch で $t = 100$。上で見たように、$\hat v_t$ のバイアス補正はこの間ずっと大きく効いている。
- exact 勾配にはサンプリングノイズがないので、2.5 (c) の「ノイズを抑える」効果はあまり効かない。主に効いているのは「**パラメータごとの歩幅の正規化**」（2.5 (a)(b)、2.6）のほう。
- CD 法（ミニバッチ）では 1 epoch に約 $1000/32 \approx 32$ 回更新するので、同じ $\eta$ でも 1 epoch あたりの移動量は exact の約32倍になりうる。

---

## 6. コードとの対応（`update_adam`）

| 数式 | コード |
|---|---|
| $g_t$ | `db, dc, dw` |
| $t$ | `self.adam_t` |
| $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ | `self.m_w = beta1 * self.m_w + (1 - beta1) * dw` |
| $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ | `self.v_w = beta2 * self.v_w + (1 - beta2) * dw**2` |
| $\hat m_t = m_t/(1-\beta_1^t)$ | `m_w_hat = self.m_w / (1 - beta1**t)` |
| $\hat v_t = v_t/(1-\beta_2^t)$ | `v_w_hat = self.v_w / (1 - beta2**t)` |
| $\theta_t = \theta_{t-1} + \eta\,\hat m_t/(\sqrt{\hat v_t}+\varepsilon)$ | `self.weights += self.learning_rate * m_w_hat / (np.sqrt(v_w_hat) + eps)` |

（$b, c$ についても同じ形。最急上昇法は `update_sgd` の `self.weights += self.learning_rate * dw`。）

符号について：通常の機械学習は損失の**最小化**なので $\theta \mathrel{-}= \dots$ と書かれることが多い。ここでは対数尤度の**最大化**なので、どちらの手法も $\theta \mathrel{+}= \dots$ になる。

---

## 参考文献

- D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," ICLR 2015. arXiv:1412.6980
- S. J. Reddi, S. Kale, and S. Kumar, "On the Convergence of Adam and Beyond," ICLR 2018.
