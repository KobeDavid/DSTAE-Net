import numpy as np
import scipy.io as scio


def loadhsi(case):
    if case == 'DS1':
        file = './data/DS1.mat'
        data = scio.loadmat(file)
        image = data['img_4d']  # (6, 224, 50, 50)
        label = data['label']   # (6, 3, 50, 50)
        M_true = data['M_nt']      # (224, 3)
        M_true0 = data['M']      # (224, 3)

    elif case == 'DS2':
        file = './data/DS2.mat'
        data = scio.loadmat(file)
        image = data['img_4d']  # (15, 198, 50, 50)
        label = data['label']  # (15, 4, 50, 50)
        M_true = data['M_nt']  # (198, 4)
        M_true0 = data['M']  # (198, 4)

    elif case == 'Lake':
        file = './data/Lake.mat'
        data = scio.loadmat(file)
        image = data['img_4d']  # (6, 173, 150, 110)
        M_true = data['M']  # (173, 3)
        M_true0 = data['M']  # (173, 3)
        label = data['label']

    T = label.shape[0]
    P = label.shape[1]
    band = image.shape[1]
    col = label.shape[2]
    row = label.shape[3]
    image = image.astype(np.float32)  # 数据类型转换
    label = label.astype(np.float32)

    return image, label, M_true0, M_true, T, P, band, col, row
