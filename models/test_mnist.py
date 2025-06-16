import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from policy_head.noise_schedulers import FlowMatchingScheduler
from policy_head.diffusion_policy import PolicyHead

# 设置随机种子
torch.manual_seed(42)

# 定义测试参数
batch_size = 128
image_size = 28  # MNIST 图片尺寸
embedding_dim = 512
width = 512
action_dim = 1
num_epochs = 20  # 定义训练的 epoch 数

# 加载 MNIST 数据集
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),  # 将像素值归一化到 [-1, 1]
])
mnist_dataset = datasets.MNIST(root="/share/project/yuqi.wang/datasets/general", train=True, transform=transform, download=True)
mnist_loader = torch.utils.data.DataLoader(mnist_dataset, batch_size=batch_size, shuffle=True)

# 从数据集中获取真实图像
real_images, _ = next(iter(mnist_loader))
real_images = real_images[:10]  # 仅取前 10 张图像

# 创建噪声调度器
noise_scheduler = FlowMatchingScheduler(sample_method="uniform", s=0.999)

# 初始化 PolicyHead 模型
model = PolicyHead(
    action_dim=action_dim,
    embedding_dim=embedding_dim,
    width=width,
    noise_scheduler=noise_scheduler,
)

# 打印模型参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")

# 将模型移动到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 定义训练步
def train_step(target_images):
    model.train()

    # 扁平化图像形状适配模型输入
    target_images = target_images.view(batch_size, -1, 1).to(device)
    noise = torch.randn_like(target_images).to(device)
    tau = noise_scheduler.sample_t(batch_size).to(device)

    # 前向传播
    output = model.forward_loss(target_images, noise, tau)
    loss = output["loss"]

    # 反向传播和优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

# 生成样本
def generate_samples(num_samples=10, image_size=28, action_dim=1, num_steps=20, device='cuda'):
    """
    Generate samples from the model and visualize them.

    Args:
        num_samples (int): Number of images to generate.
        image_size (int): Size of the images (height/width).
        action_dim (int): Dimensionality of the input actions.
        num_steps (int): Number of diffusion steps for sampling.
        device (str): Device to run the model on, e.g., 'cuda' or 'cpu'.

    Returns:
        numpy.ndarray: Generated images as a NumPy array.
    """
    model.eval()
    with torch.no_grad():
        # 生成噪声作为输入
        noise = torch.randn(num_samples, image_size * image_size, action_dim).to(device)
        
        # Generate images using the model (assuming `model.sample` exists)
        generated_images = model.sample(noise, noise_scheduler, num_steps=num_steps, device=device)
        
        # Convert generated images to image grid
        generated_images = generated_images.view(-1, 1, image_size, image_size)
        
        # Scale from [-1, 1] to [0, 1] and clamp to valid image range
        generated_images = generated_images * 0.5 + 0.5  # Rescale to [0, 1]
        generated_images = generated_images.clamp(0, 1)  # Ensure values are between 0 and 1

        # Convert the grid into a numpy array for visualization
        img = generated_images.permute(0, 2, 3, 1).cpu().numpy()  # Convert from (C, H, W) to (H, W, C)
        img = (img * 255).astype(np.uint8)  # Scale to 0-255 for visualization

    return img  # Return the generated image grid

# 训练过程
losses = []

for epoch in range(num_epochs):
    epoch_loss = 0.0
    for step, (target_images, _) in enumerate(mnist_loader):
        loss = train_step(target_images)
        epoch_loss += loss

        # 每 1000 步打印一次日志
        if (step + 1) % 1000 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}], Step [{step + 1}/{len(mnist_loader)}], Loss: {loss:.4f}")

    # 记录每个 epoch 的平均损失
    average_loss = epoch_loss / len(mnist_loader)
    losses.append(average_loss)
    print(f"Epoch [{epoch + 1}/{num_epochs}] completed. Average Loss: {average_loss:.4f}")

# 可视化损失
plt.plot(range(1, num_epochs + 1), losses, marker='o')
plt.xlabel("Epochs")
plt.ylabel("Average Loss")
plt.title("Training Loss Over Epochs")
plt.savefig(f"loss_{num_epochs}_epochs.png")

# 训练完成后生成 10 张样本
generated_images = generate_samples(num_samples=10)

# 可视化生成结果与真实图像对比
fig, axes = plt.subplots(2, 10, figsize=(10 * 2, 4))



# 绘制真实图像
for i in range(10):
    axes[0, i].imshow(real_images[i].squeeze().numpy(), cmap="gray")
    axes[0, i].axis("off")
    axes[0, i].set_title("Real")

# 绘制生成图像
for i in range(10):
    axes[1, i].imshow(generated_images[i], cmap="gray")
    axes[1, i].axis("off")
    axes[1, i].set_title("Generated")

plt.tight_layout()
plt.savefig("mnist_generated_vs_real.png")

# 保存模型权重
torch.save(model.state_dict(), "policy_head_model.pth")
print("Model weights saved to 'policy_head_model.pth'")
