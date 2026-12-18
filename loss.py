import torch
import torch.nn as nn


def l12_norm(inputs):
    out = torch.mean(torch.sum(torch.sqrt(torch.abs(inputs)), dim=0))
    return out


# class MinVolumn(nn.Module):
#     def __init__(self, band, num_classes, delta):
#         super(MinVolumn, self).__init__()
#         self.band = band
#         self.delta = delta
#         self.num_classes = num_classes
#
#     def __call__(self, edm):
#         """
#         edm: [T, L, P]   # 多时相端元
#         """
#         T = edm.shape[0]
#         loss = 0.0
#         for t in range(T):
#             edm_t = edm[t]  # [L, P]
#             edm_mean = edm_t.mean(dim=0, keepdim=True)  # 每个端元沿波段求均值
#             loss_t = ((edm_t - edm_mean) ** 2).sum() / self.band / self.num_classes
#             loss += loss_t
#
#         loss = self.delta * loss / T
#         return loss

class MinVolumn(nn.Module):
    def __init__(self, delta):
        super(MinVolumn, self).__init__()
        self.delta = delta

    def __call__(self, edm):
        if len(edm.shape) == 5:
            """
            edm: [T, P, H, W, C] 或 [C, P, H, W, T]
            """
            # if edm.dim() == 5 and edm.shape[0] != edm.shape[-1]:
            #     [T, P, H, W, C]
                # edm = edm.permute(4, 1, 2, 3, 0)  # -> [C, P, H, W, T]

            C, P, H, W, T = edm.shape
            loss = 0.0
            for t in range(T):
                edm_t = edm[..., t]  # [C, P, H, W]
                # 在空间维度上取均值，得到端元的时刻特征
                edm_t_mean = edm_t.mean(dim=1, keepdim=True)  # [C, P]
                # edm_mean = edm_t_mean.mean(dim=0, keepdim=True)  # [1, P]
                # 方差形式的体积约束
                loss_t = ((edm_t - edm_t_mean) ** 2).sum() / (C * P * H * W)
                loss += loss_t
            loss = self.delta * loss / T

        else:
            T = edm.shape[0]
            band = edm.shape[1]
            num_classes = edm.shape[2]
            loss = 0.0
            for t in range(T):
                edm_t = edm[t]  # [L, P]
                edm_mean = edm_t.mean(dim=0, keepdim=True)  # 每个端元沿波段求均值
                loss_t = ((edm_t - edm_mean) ** 2).sum() / band / num_classes
                loss += loss_t

            loss = self.delta * loss / T
        return loss


class kl_loss(nn.Module):
    def __init__(self, lambda_kl, device):
        super(kl_loss, self).__init__()
        self.lambda_kl = lambda_kl
        self.device = device

    def __call__(self, mu_pn, var_pn, mu_dM, var_dM):
        # 计算 D_KL(N(mu, σ^2) || N(0, 1))
        kl_pn = -0.5 * torch.mean(1 + var_pn - mu_pn.pow(2) - var_pn.exp())
        kl_dm = -0.5 * torch.mean(1 + var_dM - mu_dM.pow(2) - var_dM.exp())
        loss_kl = torch.max(kl_pn + kl_dm, torch.tensor(0.2, device=self.device))
        loss = self.lambda_kl * loss_kl
        return loss


class SparseLoss(nn.Module):
    def __init__(self, sparse_decay):
        super(SparseLoss, self).__init__()
        self.sparse_decay = sparse_decay

    def __call__(self, input):
        loss = l12_norm(input)
        return self.sparse_decay * loss


def reconstruction_SADloss(output, target):
    # _, band, h, w = output.shape
    # output = torch.reshape(output, (band, h * w))
    # target = torch.reshape(target, (band, h * w))
    # abundance_loss = torch.acos(torch.cosine_similarity(output, target, dim=0))
    # abundance_loss = torch.mean(abundance_loss)

    cos_sim = torch.cosine_similarity(output, target, dim=1)  # (T, R)
    # cos_sim = torch.clamp(cos_sim, -1 + 1e-7, 1 - 1e-7)  # 防止超出acos定义域
    sad = torch.acos(cos_sim)  # (T, R)
    loss = sad.mean()  # 平均时相和像素

    # T = output.shape[0]  # 时相数
    # total_loss = 0.0
    # for t in range(T):
    #     out_t = output[t]  # (band, H*W)
    #     tgt_t = target[t]  # (band, H*W)
    #     cos_sim = torch.cosine_similarity(out_t, tgt_t, dim=0)  # 对每个像素
    #     sad = torch.acos(torch.clamp(cos_sim, -1 + 1e-7, 1 - 1e-7))
    #     total_loss += torch.mean(sad)
    # loss1 = total_loss / T

    return loss
