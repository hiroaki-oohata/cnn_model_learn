# -*- coding: utf-8 -*-
# 1つの学習済みモデルから、複数層（Conv/Pool）の出力を一括で可視化する完全サンプル（順序をレイヤー名で固定）
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.utils import to_categorical
import numpy as np
import matplotlib.pyplot as plt

# ========== データ読み込み/前処理 ==========
(X_train, y_train_int), (X_test, y_test_int) = mnist.load_data()
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_train = to_categorical(y_train_int, 10)
y_test  = to_categorical(y_test_int, 10)

# ========== モデル定義（ご提示のCNNと同等） ==========
model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(16, (3, 3), activation='relu', name="conv1"),
    MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same', name="pool1"),
    Dropout(0.25, name="drop1"),
    Conv2D(32, (3, 3), activation='relu', name="conv2"),
    MaxPooling2D(pool_size=(2, 2), name="pool2"),
    Dropout(0.25, name="drop2"),
    Flatten(name="flatten"),
    Dense(64, activation='relu', name="fc1"),
    Dropout(0.5, name="drop3"),
    Dense(10, activation='softmax', name="logits")
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ========== 学習（必要に応じてデータ量/エポック調整可） ==========
model.fit(
    X_train[:5000], y_train[:5000],
    batch_size=128, epochs=3, verbose=2,
    validation_data=(X_test[:1000], y_test[:1000])
)

# ========== 多出力サブモデル（堅牢版：model.inputを使わず、新しいInputに既存レイヤーを“順番固定”で通す） ==========
vis_inp = tf.keras.Input(shape=(28, 28, 1))
x = vis_inp
tap_layers = []
outs = []

# レイヤー名で順序を固定（存在するものだけ順に通す）
for name in ["conv1", "pool1", "conv2", "pool2"]:
    try:
        lyr = model.get_layer(name)
    except ValueError:
        continue  # そのレイヤーが無い構成でも落ちない
    x = lyr(x)  # 既存インスタンスを再利用（重み共有）
    if isinstance(lyr, (Conv2D, MaxPooling2D)):
        tap_layers.append(lyr)
        outs.append(x)

activation_model = Model(inputs=vis_inp, outputs=outs)

# ========== 可視化用の入力（各数字 0〜9 の最初の1枚） ==========
idxs = []
for d in range(10):
    where = np.where(y_test_int == d)[0]
    idxs.append(int(where[0]) if len(where) else 0)
X_batch = X_test[idxs]  # 形状 (10,28,28,1)

# ========== 一回の forward で全可視化層の出力をまとめて取得 ==========
acts_list = activation_model.predict(X_batch, verbose=0)  # list of (10, H, W, C)

# ========== 各層ごとに図を作って表示 ==========
for layer_idx, (lyr, acts) in enumerate(zip(tap_layers, acts_list), start=1):
    # acts: (B, H, W, C)
    B, H, W, C = acts.shape

    # 図のレイアウト：1行目=フィルタ（Convのみ）、2行目以降=各数字の入力＋特徴マップ
    rows = B + 1
    cols = C + 1  # 左端は入力（または空白）用

    fig = plt.figure(figsize=(max(6, 0.8*cols), max(6, 0.8*rows)), constrained_layout=True)
    fig.suptitle(f"[Layer {layer_idx}] {lyr.name}   Output: {H}x{W}x{C}", fontsize=14)

    # --- 1行目：フィルタの可視化（Convのみ）。Poolは重みがないので空白を置く ---
    ax = fig.add_subplot(rows, cols, 1)
    ax.axis("off")
    if isinstance(lyr, Conv2D):
        # Convの重み: (kh, kw, Cin, Cout)
        W_k = lyr.get_weights()[0]
        kh, kw, Cin, Cout = W_k.shape
        # 入力チャネル0の断面を表示（MNISTはCin=1）
        for i in range(Cout):
            ax = fig.add_subplot(rows, cols, 1 + (i + 1))
            w2d = W_k[:, :, 0, i]
            ax.imshow(w2d, cmap='gray_r')
            ax.axis("off")
    # Pool層はフィルタが無いので1行目は空白のまま

    # --- 2行目以降：各数字の入力画像と特徴マップ（全チャネル）---
    for r in range(B):
        # 入力（左端）
        ax = fig.add_subplot(rows, cols, (r + 1) * cols + 1)
        ax.imshow(X_batch[r, :, :, 0], cmap='gray_r')
        ax.axis("off")

        # 特徴マップ C 枚をすべて
        for c in range(C):
            ax = fig.add_subplot(rows, cols, (r + 1) * cols + (c + 2))
            ax.imshow(acts[r, :, :, c], cmap='gray_r')
            ax.axis("off")

    plt.show()

# ========== 参考：最終精度の評価 ==========
test_loss, test_acc = model.evaluate(X_test[:1000], y_test[:1000], verbose=0)
print(f"Test loss: {test_loss:.4f}  |  Test accuracy: {test_acc:.4f}")
