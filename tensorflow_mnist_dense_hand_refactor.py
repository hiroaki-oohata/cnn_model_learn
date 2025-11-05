# =======================
# Imports
# =======================
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import textwrap

# ----------------------
# Kerasを使って簡単実装
# ----------------------

TRAIN_NUM = 100   # max 60000
TEST_NUM = 10     # max 10000
UNIT_NUM_1 = 16    # 1回目の畳み込み時に追加されるチャネル数
UNIT_NUM_2 = 32    # 2回目の畳み込み時に追加されるチャネル数

use_drive = True  # ← ここを True/False で切替（if 1/0 より可読）

# =======================
# Utilities
# =======================
def preprocess_mnist(x):
    """(N,28,28) -> (N,28,28,1) & [0,255] -> [0,1]"""
    x = x.reshape(-1, 28, 28, 1)
    x = x / 255
    return x

def load_and_prepare_digit(path, invert=True):
    """
    外部の手書き画像を:
      - グレースケール化
      - （必要なら）白黒反転
      - 28x28 に収まるまで等倍縮小（アスペクト比維持）
      - 黒背景の 28x28 キャンバスへ中央配置（切り抜きなし）
      - [0,1] 正規化 & (1,28,28,1) へ reshape
    して、MNIST互換のテンソルを返す
    """
    # 1) 読み込み & グレースケール
    img = Image.open(path).convert('L')

    # 2) 白黒反転（もともと黒背景・白文字なら invert=False に）
    if invert:
        img = ImageOps.invert(img)

    # 3) 28x28 に収まるまで等倍縮小（アスペクト比維持・切り抜きなし）
    img_resized = ImageOps.contain(img, (28, 28), method=Image.BILINEAR)

    # 4) 黒背景の 28x28 キャンバスへ中央配置（左右/上下の余白は自動）
    canvas = Image.new('L', (28, 28), color=0)
    offset = ((28 - img_resized.width) // 2, (28 - img_resized.height) // 2)
    canvas.paste(img_resized, offset)

    # 5) NumPy 変換 → 正規化 → (1,28,28,1)
    arr = np.array(canvas).astype('float32') / 255.0
    arr = arr.reshape(1, 28, 28, 1)
    return arr

def visualize_row_values(img2d):
    """(28,28)の2次元配列を行ごとにテキスト出力（元コードの出力形式を維持）"""
    for k in range(28):
        sig = img2d[k] * 255
        s = textwrap.wrap(str(sig.astype(int)), 200)
        print(s)

def predict_and_dump(model, img_batch, title="手書きデータの場合"):
    """推論→確率出力→各行の値出力→画像表示（元の出力を再現）"""
    print(title, end=" :  ")
    t = model.predict(img_batch, verbose=0)
    print(np.floor(t * 100))
    img2d = img_batch.reshape(28, 28)
    visualize_row_values(img2d)
    print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
    fig, ax = plt.subplots()
    ax.imshow(img2d, cmap='gray_r')

# =======================
# 1) Load Data
# =======================
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Conv2D 入力へ整形 & 正規化
X_train = preprocess_mnist(X_train[:TRAIN_NUM])
X_test  = preprocess_mnist(X_test[:TEST_NUM])

# One-hot
y_train = to_categorical(y_train)[:TRAIN_NUM]
y_test  = to_categorical(y_test)[:TEST_NUM]

# =======================
# 2) Build Model
# =======================
model = Sequential()
model.add(Conv2D(UNIT_NUM_1, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)))   # 畳み込み(1回目)
model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2), padding='same'))                       # プーリング(1回目)
model.add(Dropout(0.25))                                                                        # ドロップアウト(1回目)
model.add(Conv2D(UNIT_NUM_2, kernel_size=(3, 3), activation='relu'))                            # 畳み込み(2回目)
model.add(MaxPooling2D(pool_size=(2, 2)))                                                       # プーリング(2回目)
model.add(Dropout(0.25))                                                                        # ドロップアウト(2回目)
model.add(Flatten())                                                                            # 平坦化（一次元化）
model.add(Dense(units=64, activation='relu'))                                                   # 全結合
model.add(Dropout(0.5))                                                                         # ドロップアウト
model.add(Dense(units=10, activation='softmax'))                                                # 出力
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=['accuracy'])

w1, b1 = model.layers[0].get_weights()
print(w1.shape)  # (3, 3, 1, 16)

w2, b2 = model.layers[3].get_weights()
print(w2.shape)  # (3, 3, 16, 32)

# =======================
# 3) Train
# =======================
# batch_size: 設定したサンプル数ごとに勾配の更新を行います
# epochs:     モデルを訓練するエポック数． エポックは，提供されるxおよびyデータ全体の反復です．
#             initial_epochと組み合わせると，epochsは「最終エポック」として理解されることに注意してください．
#             epochsで与えられた反復回数の訓練をするわけではなく，単にepochsという指標に試行が達するまで訓練します．
# verbose:    0, 1または2．詳細表示モード．
#               0:標準出力にログを出力しません．
#               1:ログをプログレスバーで標準出力
#               2:エポックごとに1行のログを出力します．
history = model.fit(
    X_train, y_train,
    batch_size=128,
    epochs=100,
    verbose=0,
    validation_data=(X_test, y_test)
)

hist_df = pd.DataFrame(history.history)

# =======================
# 4) Evaluate
# =======================
scores = model.evaluate(X_test, y_test, verbose=1)
print('Test loss:', scores[0])
print('Test accuracy:', scores[1])

np.set_printoptions(formatter={'int': "{:3}".format})

# =======================
# 5) 外部画像で推論（同一処理の重複を関数で整理）
# =======================
print('use_drive=', use_drive)
if use_drive:
    # googleドライブをマウントして使用する場合
    paths = [
        'drive/My Drive/picture/oohata_tegaki_0.jpg',
        'drive/My Drive/picture/oohata_tegaki_1.jpg',
        'drive/My Drive/picture/oohata_tegaki_2.jpg',
        'drive/My Drive/picture/oohata_tegaki_3.jpg',
        'drive/My Drive/picture/oohata_tegaki_4.jpg',
        'drive/My Drive/picture/oohata_tegaki_5.jpg',
        'drive/My Drive/picture/oohata_tegaki_6.jpg',
        'drive/My Drive/picture/oohata_tegaki_7.jpg',
        'drive/My Drive/picture/oohata_tegaki_8.jpg',
        'drive/My Drive/picture/oohata_tegaki_9.jpg',
    ]
else:
    # セッションストレージ（同階層）にアップロードして使用する場合
    paths = [
        'oohata_tegaki_0.jpg',
        'oohata_tegaki_1.jpg',
        'oohata_tegaki_2.jpg',
        'oohata_tegaki_3.jpg',
        'oohata_tegaki_4.jpg',
        'oohata_tegaki_5.jpg',
        'oohata_tegaki_6.jpg',
        'oohata_tegaki_7.jpg',
        'oohata_tegaki_8.jpg',
        'oohata_tegaki_9.jpg',
    ]

for path in paths:
    img_batch = load_and_prepare_digit(path)
    predict_and_dump(model, img_batch, title="手書きデータの場合")

# =======================
# 6) グラフ表示
# =======================
metrics = ['loss', 'accuracy']
plt.figure(figsize=(10, 5))
for i, metric in enumerate(metrics, start=1):
    plt.subplot(1, len(metrics), i)
    plt.title(metric)
    plt.plot(hist_df[metric], label='training')
    plt.plot(hist_df['val_' + metric], label='test')
    plt.legend()
plt.show()
