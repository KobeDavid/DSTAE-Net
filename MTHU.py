import torch
from torch import nn
import torch.nn.functional as F
import math

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class DDSA(nn.Module):
    def __init__(self, C, d, dt):
        super().__init__()
        self.d = d  # 空间注意力的投影维度    d or C
        self.dt = dt  # 时间注意力的投影维度  dt or C

        # 归一化
        self.norm = nn.GroupNorm(1, C)

        # 空间H注意力的QKV线性层
        self.qh = nn.Linear(C, d)
        self.kh = nn.Linear(C, d)
        self.vh = nn.Linear(C, d)
        self.proj_h = nn.Linear(d, C)

        # 空间W注意力的QKV线性层
        self.qw = nn.Linear(C, dt)
        self.kw = nn.Linear(C, dt)
        self.vw = nn.Linear(C, dt)
        self.proj_w = nn.Linear(dt, C)

    def forward(self, X):
        """
        X: (T, C, H, W)
        返回同样形状的特征 (T, C, H, W)
        """
        T, C, H, W = X.shape
        X = self.norm(X)

        # ---------- H 空间注意力 ----------
        # Reshape为 (T, H, W, C)
        X_sp = X.permute(0, 2, 3, 1)
        # (T, H, C)
        X_H = X_sp.mean(dim=2)

        Qh = self.qh(X_H)  # (T, H, d)
        Kh = self.kh(X_H)  # (T, H, d)
        Vh = self.vh(X_H)  # (T, H, d)

        out_h_list = []
        for t in range(T):
            Qst = Qh[t]  # (H, d)
            Kst = Kh[t]  # (H, d)
            Vst = Vh[t]  # (H, d)

            score = Qst @ Kst.T / math.sqrt(self.d)  # (H, H)
            attn = F.softmax(score, dim=-1)
            out = attn @ Vst  # (H, d)
            out = self.proj_h(out)
            # out = F.sigmoid(self.proj_h(out))
            out_h_list.append(out)

        out_h = torch.stack(out_h_list, dim=0)  # (T, H, C)
        out_h = out_h.permute(0, 2, 1).view(T, C, H, 1)  # (T, C, H, 1)

        # ---------- W 空间注意力 ----------
        # X_sp (T, H, W, C) --> X_W (T, W, C)
        X_W = X_sp.mean(dim=1)

        Qw = self.qw(X_W)  # (T, W, C)
        Kw = self.kw(X_W)  # (T, W, C)
        Vw = self.vw(X_W)  # (T, W, C)

        out_w_list = []
        for t in range(T):
            Qst = Qw[t]  # (W, d)
            Kst = Kw[t]  # (W, d)
            Vst = Vw[t]  # (W, d)

            score = Qst @ Kst.T / math.sqrt(self.d)  # (W, W)
            attn = F.softmax(score, dim=-1)
            out = attn @ Vst  # (W, d)
            out = self.proj_w(out)
            # out = F.sigmoid(self.proj_w(out))
            out_w_list.append(out)

        out_w = torch.stack(out_w_list, dim=0)  # (T, W, C)
        out_w = out_w.permute(0, 2, 1).view(T, C, 1, W)  # (T, C, 1, W)

        # out = X * out_h * out_w
        # 空间注意力调制（推荐带轻残差）
        out = X * (1 + out_h * out_w)

        return out


class CSTA(nn.Module):
    def __init__(self, N, C, t, ratio=16):
        super().__init__()
        self.t = t  # 时间注意力的投影维度    d or C

        # 归一化
        self.norm = nn.GroupNorm(1, C)
        self.normM = nn.GroupNorm(1, N)

        # 时间注意力的QKV线性层
        self.qt = nn.Linear(C, t)
        self.kt = nn.Linear(C, t)
        self.vt = nn.Linear(C, t)
        self.proj_t = nn.Linear(t, C)

        # 动态光谱注意力
        self.GAP = nn.AdaptiveAvgPool2d((1, 1))

        # 通道权重 MLP
        self.channel_mlp = nn.Sequential(
            nn.Linear(C, C // ratio),
            nn.ReLU(),
            nn.Linear(C // ratio, C),
            nn.Sigmoid()
        )

    def forward(self, X):
        """
        X: (T, C, H, W)
        X: (T, HW, C, 1)
        返回同样形状的特征 (T, C, H, W)
        """
        T, C, H, W = X.shape
        X = self.norm(X)
        # X = X.squeeze(-1)
        # T, HW, C = X.shape
        # X = self.normM(X)

        # ---------- H 空间注意力 ----------
        # (T, H, W, C) -->  (C, T, HW)
        X_ts = X.permute(1, 2, 0, 3).reshape(H * W, T, C)
        # X_ts = X.permute(3, 0, 1, 2).reshape(C, T, H * W)
        # X_ts = X.permute(1, 0, 2)

        Q = self.qt(X_ts)  # (HW, T, C)
        K = self.kt(X_ts)  # (HW, T, C)
        V = self.vt(X_ts)  # (HW, T, C)
        # K = K.permute(0,2, 1)
        # K = K.transpose(-2, -1)
        # 批量矩阵乘：每像素 (T, C) @ (C, T) → (T, T)
        score = torch.bmm(Q, K.transpose(-2, -1)) / math.sqrt(self.t)  # [HW, T, T]
        attn = F.softmax(score, dim=-1)
        out = torch.bmm(attn, V)  # [HW, T, C]
        out = self.proj_t(out)  # [HW, T, C]

        # out_t_list = []
        # for c in range(C):
        #     Qt = Q[c]  # (T, HW)
        #     Kt = K[c]  # (T, HW)
        #     Vt = V[c]  # (T, HW)
        #
        #     score = Qt @ Kt.T / math.sqrt(self.t)  # (T, T)
        #     attn = F.softmax(score, dim=-1)
        #     out = attn @ Vt  # (T, HW)
        #     out = self.proj_t(out)
        #     # out = F.sigmoid(self.proj_t(out))
        #     out_t_list.append(out)
        #
        # out_t = torch.stack(out_t_list, dim=0)  # (C, T, HW)

        # ---------- 动态光谱注意力 ----------
        # X_ts (C, T, HW)
        # X_C = self.GAP(X_ts)
        # X_C = X_C.squeeze(0).squeeze(-1).squeeze(-1)  # (C,)
        # X_C = X_ts.mean(dim=(1, 2))  # (C,)
        # C_weights = self.channel_mlp(X_C)  # (C,)
        # C_weights = C_weights.unsqueeze(-1).unsqueeze(-1)  # (C, 1, 1)

        # X_ts (HW, T, C)
        X_raw = X_ts.mean(dim=(0, 1))  # (C,)  ← 沿 HW 和 T 平均，保留 C
        C_weights = self.channel_mlp(X_raw)  # (C,)
        out = C_weights.unsqueeze(0).unsqueeze(0) * out  # (HW, T, C)

        # out = C_weights * out_t  # (C, T, HW)

        # 残差
        out_put = X_ts + out  # (HW, T, C)

        # 还原
        out_put = out_put.permute(1, 2, 0).view(T, C, H, W)
        # out_put = out_put.permute(1, 0, 2).unsqueeze(-1)
        # out_put = out_put.unsqueeze(-1)

        return out_put


class AGFF(nn.Module):
    def __init__(self, channels, reduction=16):
        super(AGFF, self).__init__()
        # 通道压缩 + 门控生成
        reduction = min(16, channels)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # [B, C, H, W] -> [B, C, 1, 1]
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()  # 输出门控权重 [B, C, 1, 1]
        )
        # 归一化层（避免特征尺度冲突）
        # self.norm_msa = nn.LayerNorm(channels)
        self.norm_msa = nn.GroupNorm(1, channels)
        # self.norm_ts = nn.LayerNorm(channels)
        self.norm_ts = nn.GroupNorm(1, channels)

    def forward(self, msa_out, ts_out):
        """
        msa_out, ts_out: Tensor [B, C, H, W]
        return: fused_out: Tensor [B, C, H, W]
        """
        # flatten for LayerNorm compatibility: (B,C,H,W)->(B,H,W,C)
        # msa_norm = self.norm_msa(msa_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        msa_norm = self.norm_msa(msa_out)
        # ts_norm = self.norm_ts(ts_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        ts_norm = self.norm_ts(ts_out)

        gate = self.gate(msa_norm)  # [B, C, 1, 1]
        fused = gate * msa_norm + (1 - gate) * ts_norm  # 自适应融合
        return fused


class NWCAbundanceHead(nn.Module):
    def __init__(self, in_channels, num_endmembers, k=3):
        super().__init__()
        self.k = k
        self.k_sq = k * k
        self.M = num_endmembers  # 端元数 M

        # 预测 k² 个候选丰度向量（每个 M 维）
        self.conv_abundance = nn.Conv2d(
            in_channels,
            self.M * self.k_sq,
            kernel_size=k,
            padding=k // 2
        )

        # 预测 k² 个置信度
        self.conv_confidence = nn.Conv2d(
            in_channels,
            self.k_sq,
            kernel_size=k,
            padding=k // 2
        )

    def forward(self, F_up):

        B, C, H, W = F_up.size()

        # 1) 候选丰度（未归一化）
        V = self.conv_abundance(F_up)  # [B, M*k², H, W]
        V = V.view(B, self.k_sq, self.M, H, W)  # [B, k², M, H, W]
        V = torch.softmax(V, dim=2)  # M 维丰度必须非负+归一化

        # 2) 置信度
        P = self.conv_confidence(F_up)  # [B, k², H, W]
        # P = torch.softmax(P, dim=1)  # 在 k² 上归一化
        P = torch.sigmoid(P)  # 在 k² 上归一化

        # 3) 加权求和（加权 k² 个丰度）
        P = P.unsqueeze(2)  # [B, k², 1, H, W]
        A = torch.sum(V * P, dim=1)  # [B, M, H, W]

        return A, V, P


class MTHU(nn.Module):
    def __init__(self, t, band, P):
        super().__init__()
        self.t = t
        self.band = band
        self.P = P

        # ---------------Attention---------------
        # self.STA1 = STA(32 * self.P, d=32 * self.P, dt=32 * self.P)
        # self.STA2 = STA(16 * self.P, d=16 * self.P, dt=16 * self.P)
        # self.STA3 = STA(4 * self.P, d=4 * self.P, dt=4 * self.P)

        self.MSA1 = DDSA(32 * self.P, d=32 * self.P, dt=32 * self.P)
        self.MSA2 = DDSA(16 * self.P, d=16 * self.P, dt=16 * self.P)
        self.MSA3 = DDSA(4 * self.P, d=4 * self.P, dt=4 * self.P)

        self.TS1 = CSTA(N=2500, C=32 * self.P, t=32 * self.P)
        self.TS2 = CSTA(N=2500, C=16 * self.P, t=16 * self.P)
        self.TS3 = CSTA(N=2500, C=4 * self.P, t=4 * self.P)

        # self.TS1 = TS(N=1000, C=self.band, t=1000)
        # self.TS2 = TS(N=300, C=self.band, t=300)
        # self.TS3 = TS(N=32, C=self.band, t=32)

        self.Gated1 = AGFF(channels=32 * self.P)
        self.Gated2 = AGFF(channels=16 * self.P)
        self.Gated3 = AGFF(channels=4 * self.P)

        self.NWCAH = NWCAbundanceHead(self.P, self.P, 3)

        # ---------------Abun Encoder---------------
        self.encoder1 = nn.Sequential(
            nn.Conv3d(self.band, 32 * self.P, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32 * self.P),
            nn.LeakyReLU()
        )

        self.encoder2 = nn.Sequential(
            nn.Conv3d(32 * self.P, 16 * self.P, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(16 * self.P),
            nn.LeakyReLU()
        )

        self.encoder3 = nn.Sequential(
            nn.Conv3d(16 * self.P, 4 * self.P, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(4 * self.P),
            nn.LeakyReLU()
        )

        self.encoder4 = nn.Sequential(
            nn.Conv3d(4 * self.P, self.P, kernel_size=3, stride=1, padding=1),
        )

        # ---------------EEM---------------

        # SIM1 50*50 2500   Lake 16500
        self.End1 = nn.Sequential(
            nn.Conv2d(2500, 1000, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.End2 = nn.Sequential(
            nn.Conv2d(1000, 300, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.End3 = nn.Sequential(
            nn.Conv2d(300, 32, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

        self.End4 = nn.Sequential(
            nn.Conv2d(32, self.P, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid()
        )

    def Encoder(self, inputs, debug=False):
        inputs = inputs.permute(1, 0, 2, 3).unsqueeze(0)
        x1 = self.encoder1(inputs)
        x1 = x1.squeeze(0)
        x1 = x1.permute(1, 0, 2, 3)
        # x1 = self.MSA1(x1)
        # x1 = self.TS1(x1)
        x1_MSA = self.MSA1(x1)
        x1_TS = self.TS1(x1_MSA)
        x1 = self.Gated1(x1_MSA, x1_TS)
        #
        x1 =x1.permute(1, 0, 2, 3).unsqueeze(0)
        x2 = self.encoder2(x1)
        x2 = x2.squeeze(0)
        x2 = x2.permute(1, 0, 2, 3)
        # x2 = self.MSA2(x2)
        # x2 = self.TS2(x2)
        x2_MSA = self.MSA2(x2)
        x2_TS = self.TS2(x2_MSA)
        x2 = self.Gated2(x2_MSA, x2_TS)

        x2 = x2.permute(1, 0, 2, 3).unsqueeze(0)
        x3 = self.encoder3(x2)
        x3 = x3.squeeze(0)
        x3 = x3.permute(1, 0, 2, 3)
        # x3 = self.MSA3(x3)
        # x3 = self.TS3(x3)
        x3_MSA = self.MSA3(x3)
        x3_TS = self.TS3(x3_MSA)
        x3 = self.Gated3(x3_MSA, x3_TS)

        x3 = x3.permute(1, 0, 2, 3).unsqueeze(0)
        x4 = self.encoder4(x3)
        # A = F.softmax(x4, dim=1)
        A0 = F.softmax(x4, dim=1)

        x4 = x4.permute(0, 2, 1, 3, 4).squeeze(0)
        A, V, P = self.NWCAH(x4)
        #
        A = F.softmax(A, dim=1)

        return A, x4, V, P, A0
        # return A, x4

    def EEM(self, inputs):
        T, C, H, W = inputs.shape
        inputs = torch.reshape(inputs, (T, C, H * W))
        inputs = inputs.permute(0, 2, 1).unsqueeze(-1)  # [6, 15000, 173, 1]

        E1 = self.End1(inputs)
        # E1 = self.TS1(E1)
        E2 = self.End2(E1)
        # E2 = self.TS2(E2)
        E3 = self.End3(E2)
        # E3 = self.TS3(E3)

        E4 = self.End4(E3)
        E = E4.squeeze(-1)
        # E = E.permute(0, 2, 1)
        E = E.transpose(1, 2)
        return E

    def forward(self, x):
        abundance, F0, V0, P0, A0 = self.Encoder(x)
        # abundance, F0 = self.Encoder(x)
        # abundance = self.Encoder(x)
        # abundance = abundance.permute(0, 2, 1, 3, 4).squeeze(0)
        T, P, H, W = abundance.shape
        EM = self.EEM(x)
        A_hat = abundance.reshape(T, P, H * W)

        Y = EM @ A_hat

        return A_hat, Y, EM, V0, P0, F0, A0
        # return A_hat, Y, EM, F0
        # return A_hat, Y, EM
