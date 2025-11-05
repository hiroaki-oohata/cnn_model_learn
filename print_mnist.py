# -*- coding: utf-8 -*-
# MNIST（train/test）の先頭 N 枚をグリッドで全表示（PDF保存 or 画面表示）

from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ====== 枚数指定 ======
TRAIN_NUM = 400    # max 60000
TEST_NUM  = 400    # max 10000

# ====== 表示設定 ======
ROWS = 20          # 1ページの行数
COLS = 20          # 1ページの列数
SAVE_TO_PDF = False # True: PDF保存 / False: 画面表示
TRAIN_PDF = f"mnist_train_{TRAIN_NUM}.pdf"
TEST_PDF  = f"mnist_test_{TEST_NUM}.pdf"

# ====== データ読込 ======
(X_train_all, y_train_all), (X_test_all, y_test_all) = mnist.load_data()

# 範囲クリップ
TRAIN_NUM = int(max(0, min(TRAIN_NUM, len(X_train_all))))
TEST_NUM  = int(max(0, min(TEST_NUM,  len(X_test_all))))

# 先頭 N 枚を抽出
X_train, y_train = X_train_all[:TRAIN_NUM], y_train_all[:TRAIN_NUM]
X_test,  y_test  = X_test_all[:TEST_NUM],   y_test_all[:TEST_NUM]

def show_dataset_all(name, images, labels, rows=20, cols=20, save_pdf=True, pdf_path="out.pdf"):
    """(N,28,28) を rows×cols のタイルでページ分割して全表示。"""
    N = images.shape[0]
    if N == 0:
        print(f"{name}: 0 枚（スキップ）")
        return

    per_page = rows * cols
    num_pages = (N + per_page - 1) // per_page

    pdf = PdfPages(pdf_path) if save_pdf else None

    for p in range(num_pages):
        start = p * per_page
        end = min(start + per_page, N)

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.6, rows * 0.6))
        fig.suptitle(f"{name}  page {p+1}/{num_pages}  (images {start}..{end-1})", fontsize=12)

        axes = np.array(axes).reshape(rows * cols)
        for i, ax in enumerate(axes):
            ax.axis("off")
            idx = start + i
            if idx < end:
                ax.imshow(images[idx], cmap='gray_r', interpolation='nearest')
                ax.text(1, 4, str(labels[idx]), color="black",
                        fontsize=6, ha='left', va='top',
                        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if save_pdf:
            pdf.savefig(fig); plt.close(fig)
        else:
            plt.show()

    if save_pdf:
        pdf.close()
        print(f"{name}: {N} 枚 → {num_pages} ページで保存: {pdf_path}")

# ====== 実行 ======
show_dataset_all("MNIST Train", X_train, y_train,
                 rows=ROWS, cols=COLS, save_pdf=SAVE_TO_PDF, pdf_path=TRAIN_PDF)

show_dataset_all("MNIST Test",  X_test,  y_test,
                 rows=ROWS, cols=COLS, save_pdf=SAVE_TO_PDF,  pdf_path=TEST_PDF)
