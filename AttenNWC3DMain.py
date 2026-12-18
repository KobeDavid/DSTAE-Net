import os
import numpy as np
import thop
import torch
import scipy.io as scio
import torch.utils
import torch.utils.data as Data
from matplotlib import pyplot as plt
from torch import nn
from time import time
from tqdm import tqdm
from model.AttenNWC3D import MTHU
from utils.loadhsi import loadhsi
from utils.evaluation import result_em
from utils.EvaTM import result_em_per_tp
from thop import profile, clever_format
from utils.loss import MinVolumn, reconstruction_SADloss, kl_loss
from debug_msa_ts_v2 import debug_msa_ts_v2
import json


output_path = './result_out/'
if not os.path.exists(output_path):
    os.makedirs(output_path)

opresult_path = './opresult/'
if not os.path.exists(opresult_path):
    os.makedirs(opresult_path)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print('training on', device)

cases = ['DS1', 'DS2', 'Lake']
case = cases[1]
print(case)
epochs = 400


# ---------------------权重设置---------------------s
def weights_init(m):
    classname = m.__class__.__name__  # 根据m的具体输入来设置对应的值
    if hasattr(m, 'weight') and m.weight is not None:
        if classname.find('Conv') != -1:
            nn.init.kaiming_uniform_(m.weight.data)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
    if hasattr(m, 'bias') and m.bias is not None:
        nn.init.constant_(m.bias.data, 0)


def train(lr=7e-3, alpha=0.01, beta=5e-4, delta=0.011):

    # -----------load dataset and set parameter-----------
    # 图像, 丰度，端元, 时相数, 端元数，波段数，col，row
    Image, A_true, M_true, _, T, P, band, col, row = loadhsi(case)
    batch_size = T

    Image = torch.tensor(Image).to(device)
    X = Image  # (6, 224, 50, 50)

    Label_train = Data.TensorDataset(X)
    label_train_loader = Data.DataLoader(Label_train, batch_size=batch_size, shuffle=True)

    model = MTHU(T, band, P).to(device)
    model.apply(weights_init)


    model.eval()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # -----------loss funtion-----------
    # criterionVolumn = MinVolumn(band, P, delta)
    criterionVolumn = MinVolumn(delta)

    # -----------train-----------
    tic = time()
    loss = 0
    losses = []
    for epoch in tqdm(range(epochs)):
        model.train()
        for step, traindata in enumerate(label_train_loader):
            x = traindata[0]

            abun, Y, M_hat = model(x)
            # abun, Y, M_hat = model(x)

            x = torch.reshape(x, (T, band, col * row))

            # reconstruction loss
            MSE = ((Y - x) ** 2).sum() / x.shape[0] / x.shape[1] / (col * row)

            SAD_R = reconstruction_SADloss(Y, x)

            Volumn = criterionVolumn(M_hat)

            loss = alpha * MSE + beta * SAD_R + Volumn

            optimizer.zero_grad()  # 清空过往梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 根据梯度更新网络参数
        losses.append(loss.detach().cpu().numpy())

    toc = time()

    scio.savemat(output_path + 'loss.mat', {'loss': losses})

    # -----------result-----------
    model.eval()

    with torch.no_grad():

        # abun, Y_hat, M_hat = model(X)  # (T, P, N) (T, band, N) (T, band, P)
        abun, Y_hat, M_hat, V0, P0, F0, A1 = model(X)  # (T, P, N) (T, band, N) (T, band, P)
        # V0 = V0.detach().cpu().numpy()
        # P0 = P0.detach().cpu().numpy()
        # # A0 = A1.detach().cpu().numpy()
        # F0 = F0.detach().cpu().numpy()
        # A1 = A1.detach().cpu().numpy()
        # scio.savemat(output_path + 'DS2results_A_F.mat', {'P0': P0,
        #                                                 'V0': V0,
        #                                                 'A1': A1,
        #                                                    'F0': F0,})
        M_hat = M_hat.cpu().data.numpy()  # (T, band, P)
        M_hat = M_hat.transpose((1, 2, 0))  # (band, P, T)

        Y_hat = Y_hat.cpu().data.numpy()  # (T, band, N)
        Y_hat = Y_hat.transpose((1, 2, 0))  # (band, N, T)
        Y_ture = Image.reshape(T, band, col * row).cpu().numpy().transpose((1, 2, 0))  # (band, N, T)

        A_hat = abun.cpu().data.numpy()  # (T, P, N)
        A_hat = A_hat.transpose((1, 2, 0))  # (P, N, T)
        A_true = A_true.reshape(T, P, col * row).transpose((1, 2, 0))  # (P, N, T)

        dev = np.zeros([P, P])
        for i in range(P):
            for j in range(P):
                dev[i, j] = np.mean((A_hat[i, :, :] - A_true[j, :, :]) ** 2)  # 平均所有时相和像素
        pos = np.argmin(dev, axis=0)
        # print(pos)
        A_hat = A_hat[pos, :, :]
        M_hat = M_hat[:, pos, :]  # 保持同一套排列对齐所有时相
        # result_em         result_em_per_tp
        NRMSEA, NRMSEM, SAMM, NRMSEY = result_em(Y_hat, Y_ture,
                                                 M_hat, M_true,
                                                 A_hat, A_true, T, P)

        scio.savemat(output_path + 'results_DS1_1.mat', {'EM': M_hat,
                                                         'A': A_hat,
                                                         'Y_hat': Y_hat,
                                                         })

    return NRMSEA, NRMSEM, SAMM, NRMSEY, toc - tic


if __name__ == '__main__':
    NRMSEA, NRMSEM, SAMM, NRMSEY, tim = train()

    print('*' * 70)
    print('time elapsed:', tim)
    print('RESULTS:')
    print('NRMSE_A:', NRMSEA)
    print('NRMSE_M:', NRMSEM)
    print('SAM_M', SAMM)
    print('NRMSE_Y', NRMSEY)
    print('-' * 50)
