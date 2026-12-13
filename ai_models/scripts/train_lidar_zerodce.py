import pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"[INFO] Egitim Cihazi: {device}")

class LidarGuidedZeroDCE(nn.Module):
    def __init__(self, num_iters=8, base_ch=32):
        super().__init__()
        self.num_iters = num_iters
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(4, base_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(base_ch, base_ch, 3, padding=1)
        self.conv3 = nn.Conv2d(base_ch, base_ch, 3, padding=1)
        self.conv4 = nn.Conv2d(base_ch, base_ch, 3, padding=1)
        self.conv5 = nn.Conv2d(base_ch * 2, base_ch, 3, padding=1)
        self.conv6 = nn.Conv2d(base_ch * 2, base_ch, 3, padding=1)
        self.conv7 = nn.Conv2d(base_ch * 2, 3 * num_iters + 1, 3, padding=1)

    def forward(self, x):
        rgb = x[:, :3, :, :]
        f1 = self.relu(self.conv1(x))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))
        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))
        out = self.conv7(torch.cat([f1, f6], dim=1))
        curves = torch.tanh(out[:, :-1, :, :])
        confidence = torch.sigmoid(out[:, -1:, :, :])
        enhanced = rgb
        for i in range(self.num_iters):
            alpha = curves[:, i*3:(i+1)*3, :, :]
            enhanced = enhanced + alpha * (torch.pow(enhanced, 2) - enhanced)
        enhanced = torch.clamp(enhanced, 0.0, 1.0)
        return enhanced, confidence

def physics_guided_loss(low_rgb, depth, enhanced):
    mean_pool = F.avg_pool2d(enhanced, 16)
    loss_exp = torch.mean(torch.pow(mean_pool - 0.45, 2))
    mean_rgb = torch.mean(enhanced, dim=(2, 3))
    loss_col = ((mean_rgb[:, 0] - mean_rgb[:, 1])**2 + (mean_rgb[:, 1] - mean_rgb[:, 2])**2 + (mean_rgb[:, 2] - mean_rgb[:, 0])**2).mean()
    grad_x = torch.abs(enhanced[:, :, :, :-1] - enhanced[:, :, :, 1:])
    grad_y = torch.abs(enhanced[:, :, :-1, :] - enhanced[:, :, 1:, :])
    depth_dx = torch.abs(depth[:, :, :, :-1] - depth[:, :, :, 1:])
    depth_dy = torch.abs(depth[:, :, :-1, :] - depth[:, :, 1:, :])
    loss_tv = (grad_x * torch.exp(-10.0 * depth_dx)).mean() + (grad_y * torch.exp(-10.0 * depth_dy)).mean()
    return 10.0 * loss_exp + 5.0 * loss_col + 20.0 * loss_tv

def generate_batch(batch_size=12, H=128, W=256):
    clean = torch.rand(batch_size, 3, H, W, device=device) * 0.3 + 0.35
    depth = torch.ones(batch_size, 1, H, W, device=device) * 0.8
    for b in range(batch_size):
        for _ in range(2):
            x1 = np.random.randint(20, W - 70)
            y1 = np.random.randint(H // 2, H - 40)
            wb = np.random.randint(35, 65)
            hb = np.random.randint(20, 35)
            clean[b, :, y1:y1+hb, x1:x1+wb] = torch.rand(3, 1, 1, device=device) * 0.5 + 0.3
            depth[b, :, y1:y1+hb, x1:x1+wb] = np.random.uniform(0.15, 0.45)
    lux = torch.rand(batch_size, 1, 1, 1, device=device) * 0.04 + 0.01
    low_rgb = clean * lux
    noise = torch.randn_like(low_rgb) * torch.sqrt(low_rgb * 0.02 + 1e-5)
    return torch.clamp(low_rgb + noise, 0.0, 1.0), depth

model = LidarGuidedZeroDCE().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
t0 = time.time()
for epoch in range(1, 121):
    low_rgb, depth = generate_batch()
    opt.zero_grad()
    enh, conf = model(torch.cat([low_rgb, depth], dim=1))
    loss = physics_guided_loss(low_rgb, depth, enh)
    loss.backward()
    opt.step()
    if epoch % 30 == 0:
        print(f"Epoch {epoch:3d}/120 | Physics Loss: {loss.item():.4f} | Time: {time.time()-t0:.2f}s")

pathlib.Path("ai_models/weights").mkdir(parents=True, exist_ok=True)
model_cpu = model.to("cpu").eval()
dummy = torch.randn(1, 4, 240, 400)
onnx_path = "ai_models/weights/lidar_guided_zerodce.onnx"
torch.onnx.export(model_cpu, dummy, onnx_path, input_names=["rgbd_input"], output_names=["enhanced_rgb", "confidence_map"], opset_version=17)
print(f"[SUCCESS] Model ONNX hazir: {onnx_path}")
