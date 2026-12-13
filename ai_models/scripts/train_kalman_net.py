import pathlib, time, torch, torch.nn as nn

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class KalmanNet3D(nn.Module):
    def __init__(self, state_dim=6, obs_dim=3, hidden_dim=32):
        super().__init__()
        # Girdi: [innovation(3), state_diff(6), cam_confidence(1), lux_level(1)] = 11 özellik
        self.gru = nn.GRU(input_size=11, hidden_size=hidden_dim, batch_first=True)
        # Çıktı: 6x3 = 18 elemanlı dinamik Kalman Kazanç Matrisi (K_t)
        self.fc_gain = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, state_dim * obs_dim)
        )

    def forward(self, feat, h_in):
        # feat: [B, 1, 11], h_in: [1, B, 32]
        out, h_out = self.gru(feat, h_in)
        k_gain = self.fc_gain(out[:, -1, :]).view(-1, 6, 3)
        return k_gain, h_out

model = KalmanNet3D().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
t0 = time.time()

for epoch in range(1, 101):
    # Gerçekçi 3D kinematik yörünge + düşük ışıkta artan kamera gürültüsü
    B, T = 16, 20
    dt = 1.0 / 30.0
    pos = torch.randn(B, 3, device=device) * 10.0
    vel = torch.randn(B, 3, device=device) * 4.0
    est_pos = pos.clone()
    est_vel = vel.clone()
    h = torch.zeros(1, B, 32, device=device)
    loss_total = 0.0

    for step in range(T):
        # Ani manevra ivmesi
        acc = torch.sin(torch.tensor(step * 0.3, device=device)) * 1.5
        vel = vel + acc * dt
        pos = pos + vel * dt

        # Fiziksel tahmin adımı (x_pred = F * x)
        pred_pos = est_pos + est_vel * dt
        pred_vel = est_vel

        # Düşük ışıkta gürültülü füzyon ölçümü
        lux = torch.rand(B, 1, device=device) * 0.05 + 0.005
        noise_std = 0.05 + (0.04 / lux) * 0.15
        z = pos + torch.randn_like(pos) * noise_std
        innov = z - pred_pos
        conf = torch.clamp(lux * 15.0, 0.05, 0.95)

        feat = torch.cat([innov, est_pos - pred_pos, est_vel - pred_vel, conf, lux], dim=1).unsqueeze(1)
        K, h = model(feat, h)

        # Durum güncellemesi: x_new = x_pred + K * innovation
        delta = torch.bmm(K, innov.unsqueeze(-1)).squeeze(-1)
        est_pos = pred_pos + delta[:, :3]
        est_vel = pred_vel + delta[:, 3:]
        loss_total = loss_total + torch.mean((est_pos - pos)**2) + 0.2 * torch.mean((est_vel - vel)**2)

    opt.zero_grad()
    loss_total.backward()
    opt.step()

model_cpu = model.to("cpu").eval()
dummy_feat = torch.randn(1, 1, 11)
dummy_h = torch.zeros(1, 1, 32)
onnx_b = "ai_models/weights/kalman_net_3d.onnx"
torch.onnx.export(model_cpu, (dummy_feat, dummy_h), onnx_b,
                  input_names=["telemetry_feat", "h_in"],
                  output_names=["kalman_gain_6x3", "h_out"], opset_version=17)
print(f"[SUCCESS] KalmanNet3D ONNX hazir: {onnx_b} | Egitim suresi: {time.time()-t0:.2f}s")
