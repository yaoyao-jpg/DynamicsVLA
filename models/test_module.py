import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from policy_head.noise_schedulers import FlowMatchingScheduler
from policy_head.diffusion_policy import PolicyHead

# 设置随机种子以保证实验结果可复现
torch.manual_seed(42)

# 定义测试参数
batch_size = 4
seq_len = 8
action_dim = 7
embedding_dim = 16
width = 32

# 创建噪声调度器实例
noise_scheduler = FlowMatchingScheduler()

# 初始化PolicyHead模型
model = PolicyHead(
    action_dim=action_dim,
    embedding_dim=embedding_dim,
    width=width,
    noise_scheduler=noise_scheduler,
)

# 将模型移动到GPU（如果可用）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 定义线性运动模型目标动作数据 (B, T, D)，范围为[-1, 1]
def generate_target_action(batch_size, seq_len, action_dim):
    t = torch.linspace(-1, 1, seq_len).view(1, -1, 1).repeat(batch_size, 1, action_dim)
    velocity = torch.rand(batch_size, 1, action_dim) * 2 - 1  # 随机初始速度，范围[-1, 1]
    start_pos = torch.rand(batch_size, 1, action_dim) * 2 - 1  # 随机初始位置，范围[-1, 1]
    return start_pos + velocity * t

# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 记录生成结果
generated_sequences = []

def train_step():
    model.train()

    # 生成目标动作序列
    target_action = generate_target_action(batch_size, seq_len, action_dim).to(device)

    # 添加噪声
    noise = torch.randn_like(target_action).to(device)
    tau = noise_scheduler.sample_t(batch_size).to(device)

    # 前向传播
    output = model.forward_loss(target_action, noise, tau)
    loss = output["loss"]

    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

def generate_samples():
    model.eval()

    # 从模型中生成动作序列
    with torch.no_grad():
        noise = torch.randn(batch_size, seq_len, action_dim).to(device)
        generated_action = model.sample(noise, noise_scheduler, num_steps=10, device=device)
        return generated_action.cpu()

# 训练过程
num_iterations = 50000
losses = []

for step in range(num_iterations):
    loss = train_step()
    losses.append(loss)

    # 每 100 步生成一次样本
    if (step + 1) % 1000 == 0:
        generated_action = generate_samples()
        generated_sequences.append(generated_action)
        print(f"Step {step + 1}/{num_iterations}, Loss: {loss:.4f}")

# 可视化损失
# plt.plot(losses)
# plt.xlabel("Training Steps")
# plt.ylabel("Loss")
# plt.title("Training Loss")
# plt.savefig("loss.png")

# 可视化生成结果与真实分布对比
for idx, seq in enumerate(generated_sequences):
    plt.hist(seq.numpy().flatten(), bins=50, alpha=0.5, label=f"Step {idx * 1000 + 1000}")
plt.hist(generate_target_action(1, seq_len, action_dim).numpy().flatten(), bins=50, alpha=0.5, label="Target")
plt.legend()
plt.title("Generated Action Distribution vs Target")
plt.savefig("generated_vs_target.png")
