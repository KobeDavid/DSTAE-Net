import numpy as np
from skimage.metrics import structural_similarity as ssim


def SSIM_Y(Y_hat, Y_true, nr, nc):
    """
    Calculate SSIM between reconstructed HSI and input HSI.

    Y_hat  : [L, N, T]
    Y_true : [L, N, T]
    """
    L, N, T = Y_true.shape

    ssim_val = 0.0

    for t in range(T):
        for l in range(L):

            # [N] -> [nr, nc]
            img_true = Y_true[l, :, t].reshape(nr, nc)
            img_hat = Y_hat[l, :, t].reshape(nr, nc)

            # data range for this spectral band
            data_range = max(
                img_true.max(),
                img_hat.max()
            ) - min(
                img_true.min(),
                img_hat.min()
            )

            if data_range < 1e-10:
                data_range = 1.0

            ssim_val += (
                1.0 / (T * L)
            ) * ssim(
                img_true,
                img_hat,
                data_range=data_range
            )

    return ssim_val


def SAM_Y(Y_hat, Y_true):
    """
    Calculate spectral angle between reconstructed
    and input spectra.

    Y_hat  : [L, N, T]
    Y_true : [L, N, T]

    Return:
        Mean spectral angle in radians.
    """
    L, N, T = Y_true.shape

    sam_val = 0.0

    for t in range(T):

        Y_t_true = Y_true[..., t]   # [L, N]
        Y_t_hat = Y_hat[..., t]     # [L, N]

        for n in range(N):

            v_true = Y_t_true[:, n]
            v_hat = Y_t_hat[:, n]

            denominator = (
                np.linalg.norm(v_true)
                * np.linalg.norm(v_hat)
            )

            if denominator < 1e-10:
                angle = 0.0
            else:
                cos_theta = np.dot(v_true, v_hat) / denominator
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                angle = np.arccos(cos_theta)

            sam_val += (
                1.0 / (T * N)
            ) * angle

    return sam_val


def SIM_Y(Y_hat, Y_true):
    """
    Calculate spectral similarity between reconstructed
    and input spectra using cosine similarity.

    Y_hat  : [L, N, T]
    Y_true : [L, N, T]

    Return:
        Mean spectral similarity.
    """
    L, N, T = Y_true.shape

    sim_val = 0.0

    for t in range(T):

        Y_t_true = Y_true[..., t]   # [L, N]
        Y_t_hat = Y_hat[..., t]     # [L, N]

        for n in range(N):

            v_true = Y_t_true[:, n]
            v_hat = Y_t_hat[:, n]

            denominator = (
                np.linalg.norm(v_true)
                * np.linalg.norm(v_hat)
            )

            if denominator < 1e-10:
                similarity = 0.0
            else:
                similarity = np.dot(v_true, v_hat) / denominator

            sim_val += (
                1.0 / (T * N)
            ) * similarity

    return sim_val

def NRMSE_M(M_true, M_est):
    """
    M_true: np.ndarray, shape [L, P, nr, nc, T]
    M_est:  either np.ndarray of shape [L, P, nr, nc, T]
            or list of T arrays each [L, P]
    """
    L, P, nr, nc, T = M_true.shape
    nrmse_val = 0.0

    # 如果 M_est 是一个张量且维度小于 4，说明它是 [L, P, T]，需要拆成 list
    if not isinstance(M_est, list) and M_est.ndim < 4:
        M_est_list = [M_est[:, :, t] for t in range(M_est.shape[2])]
    else:
        M_est_list = M_est if isinstance(M_est, list) else None

    # ---------- 情况 1: M_est 是 list ----------
    if isinstance(M_est_list, list):
        for i in range(nr):
            for j in range(nc):
                for t in range(T):
                    diff = M_true[:, :, i, j, t] - M_est_list[t]
                    nrmse_val += (1.0 / (T * nr * nc)) * np.sum(diff ** 2) / np.sum(M_true[:, :, i, j, t] ** 2)

    # ---------- 情况 2: M_est 是 ndarray ----------
    else:
        for i in range(nr):
            for j in range(nc):
                for t in range(T):
                    diff = M_true[:, :, i, j, t] - M_est[:, :, i, j, t]
                    nrmse_val += (1.0 / (T * nr * nc)) * np.sum(diff ** 2) / np.sum(M_true[:, :, i, j, t] ** 2)

    return np.sqrt(nrmse_val)


import numpy as np


def SAM_M(M_true, M_est):
    """
    Compute mean Spectral Angle Mapper (SAM) between estimated and true endmembers.

    Parameters:
    -----------
    M_true : np.ndarray
        Shape [L, P, nr, nc, T]
    M_est : np.ndarray or list
        Either shape [L, P, nr, nc, T] or list of T arrays [L, P]

    Returns:
    --------
    sam_val : float
        Mean SAM value
    """
    L, P, nr, nc, T = M_true.shape
    sam_val = 0.0

    # 若 M_est 是三维 (L,P,T)，拆为 list
    if not isinstance(M_est, list) and M_est.ndim < 4:
        M_est_list = [M_est[:, :, t] for t in range(M_est.shape[2])]
    else:
        M_est_list = M_est if isinstance(M_est, list) else None

    # ---------- 情况 1: M_est 是 list ----------
    if isinstance(M_est_list, list):
        for i in range(nr):
            for j in range(nc):
                for t in range(T):
                    for p in range(P):
                        v1 = M_true[:, p, i, j, t]
                        v2 = M_est_list[t][:, p]
                        num = np.dot(v1, v2)
                        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
                        if denom == 0:
                            angle = 0
                        else:
                            cos_val = np.clip(num / denom, -1, 1)
                            angle = np.arccos(cos_val)
                        sam_val += (1.0 / (T * nr * nc * P)) * angle

    # ---------- 情况 2: M_est 是 ndarray ----------
    else:
        for i in range(nr):
            for j in range(nc):
                for t in range(T):
                    for p in range(P):
                        v1 = M_true[:, p, i, j, t]
                        v2 = M_est[:, p, i, j, t]
                        num = np.dot(v1, v2)
                        denom = np.linalg.norm(v1) * np.linalg.norm(v2)
                        if denom == 0:
                            angle = 0
                        else:
                            cos_val = np.clip(num / denom, -1, 1)
                            angle = np.arccos(cos_val)
                        sam_val += (1.0 / (T * nr * nc * P)) * angle

    return sam_val


def result_em(Y_hat, Y_true, M_hat, M_true, A_hat, A_true, T, P):
    # Abundance shape [P, N, T]
    NRMSEA_val = 0.0
    for t in range(T):
        numerator = np.sum((A_true[..., t] - A_hat[..., t]) ** 2)
        denominator = np.sum(A_true[..., t] ** 2)
        NRMSEA_val += (1 / T) * (numerator / denominator)
    NRMSEA = np.sqrt(NRMSEA_val)

    if len(M_hat.shape) == 3:
        # Endmember shape [L, P, T]
        NRMSEM_val = 0.0
        for t in range(T):
            # M_true[..., t] and M_est[..., t] are [L,P]
            numerator = np.sum((M_true - M_hat[..., t]) ** 2)
            denominator = np.sum(M_true ** 2)
            NRMSEM_val += (1 / T) * (numerator / denominator)
        NRMSEM = np.sqrt(NRMSEM_val)
    else:
        NRMSEM = NRMSE_M(M_true, M_hat)

    if len(M_hat.shape) == 3:
        SAMM_val = 0.0
        for t in range(T):
            for p in range(P):
                m_true = M_true[:, p]
                m_est = M_hat[:, p, t]
                cos_theta = np.dot(m_true, m_est) / (np.linalg.norm(m_true) * np.linalg.norm(m_est) + 1e-10)
                cos_theta = np.clip(cos_theta, -1.0, 1.0)
                SAMM_val += (1 / (T * P)) * np.arccos(cos_theta)
        SAMM = SAMM_val
    else:
        SAMM = SAM_M(M_true, M_hat)

    # Y shape [L, N, T]
    NRMSEY_val = 0.0
    for t in range(T):
        Y_t_true = Y_true[..., t]  # shape [L, N]
        Y_t_est = Y_hat[..., t]  # shape [L, N]

        # 对每个像素计算平方误差 / 真实范数平方
        numerator = np.sum((Y_t_true - Y_t_est) ** 2, axis=0)  # [N,]
        denominator = np.sum(Y_t_true ** 2, axis=0)  # [N,]
        NRMSEY_val += (1 / T) * np.mean(numerator / (denominator + 1e-10))
    NRMSEY = np.sqrt(NRMSEY_val)

    # SSIMY = SSIM_Y(Y_hat, Y_true, 150, 110)
    # SAMY = SAM_Y(Y_hat, Y_true)
    # SIMY = SIM_Y(Y_hat, Y_true)
    return NRMSEA, NRMSEM, SAMM, NRMSEY

    # return NRMSEA, NRMSEM, SAMM, NRMSEY, SSIMY, SAMY, SIMY
