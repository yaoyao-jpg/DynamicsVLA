import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from policy_head.noise_schedulers import FlowMatchingScheduler
from policy_head.diffusion_policy import PolicyHead
import numpy as np

# 设置随机种子
torch.manual_seed(42)

# 定义测试参数
batch_size = 10  # Generate exactly 10 images for visualization
image_size = 28  # MNIST 图片尺寸
embedding_dim = 512
width = 512
action_dim = 1

# 加载 MNIST 数据集（仅用于后续可视化）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),  # 将像素值归一化到 [-1, 1]
])
mnist_dataset = datasets.MNIST(root="/share/project/yuqi.wang/datasets/general", train=True, transform=transform, download=True)
mnist_loader = torch.utils.data.DataLoader(mnist_dataset, batch_size=batch_size, shuffle=True)

# 创建噪声调度器
noise_scheduler = FlowMatchingScheduler()

# 初始化 PolicyHead 模型
model = PolicyHead(
    action_dim=action_dim,
    embedding_dim=embedding_dim,
    width=width,
    noise_scheduler=noise_scheduler,
)

# 加载模型权重
model.load_state_dict(torch.load("policy_head_model.pth"))
model.eval()  # 设置为评估模式

# 将模型移动到 GPU 或 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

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

# 生成 10 张样本
generated_images = generate_samples(num_samples=10)

# 可视化生成的图像
fig, axes = plt.subplots(1, 10, figsize=(20, 2))

# 绘制生成图像
for i in range(10):
    axes[i].imshow(generated_images[i], cmap='gray')  # Use 'gray' colormap for grayscale images
    axes[i].axis("off")
    axes[i].set_title(f"Gen {i+1}")

plt.tight_layout()
plt.savefig("mnist_generated_samples_inference.png")
plt.show()
