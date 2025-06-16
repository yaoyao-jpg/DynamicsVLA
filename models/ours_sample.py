import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image
from torchvision.utils import make_grid
import numpy as np
from dit import DiT_Llama  # 确保此模块导入正确
from ours import FlowMatching  # 确保此模块导入正确

# 设置是否使用 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(checkpoint_path, model, device):
    """
    加载检查点并恢复模型权重。

    Args:
        checkpoint_path (str): 模型检查点文件的路径。
        model (nn.Module): 要加载权重的模型。
        device (torch.device): 设备 (CPU 或 GPU)。

    Returns:
        nn.Module: 加载了权重的模型。
    """
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()  # 设置为评估模式
    print(f"Model loaded from {checkpoint_path}")
    return model

def inference(model, dataloader, num_samples=16):
    """
    使用加载的模型进行推断。

    Args:
        model (nn.Module): 加载了权重的模型。
        dataloader (DataLoader): 数据加载器，用于提供输入数据。
        num_samples (int): 要生成的样本数。

    Returns:
        list: 生成的图像序列。
    """
    with torch.no_grad():
        cond = torch.arange(0, num_samples).cuda() % 10  # 类别条件
        uncond = torch.ones_like(cond) * 10  # 无条件条件

        init_noise = torch.randn(num_samples, 1, 28, 28).cuda()  # 初始噪声
        images = model.sample(init_noise, cond, uncond, sample_steps=5)  # 使用模型生成图像

        # 转换生成的图像为 GIF 序列
        gif = []
        for image in images:
            # 反归一化
            image = image * 0.5 + 0.5
            image = image.clamp(0, 1)  # 确保值在 [0, 1] 范围内
            x_as_image = make_grid(image.float(), nrow=4)
            img = x_as_image.permute(1, 2, 0).cpu().numpy()
            img = (img * 255).astype(np.uint8)
            gif.append(Image.fromarray(img))

        return gif

def save_gif(gif, output_path):
    """
    保存生成的 GIF 文件。

    Args:
        gif (list): 生成的图像序列。
        output_path (str): 输出 GIF 文件的路径。
    """
    gif[0].save(
        output_path,
        save_all=True,
        append_images=gif[1:],
        duration=100,
        loop=0,
    )
    print(f"GIF saved at {output_path}")

if __name__ == "__main__":
    # 设置数据集和转换
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # 加载 MNIST 或 CIFAR 数据集进行推断
    dataset_name = "mnist"  # 选择数据集（mnist 或 cifar）
    if dataset_name == "mnist":
        fdatasets = datasets.MNIST
        channels = 1
        model = DiT_Llama(
            channels, 28, dim=64, n_layers=6, n_heads=4, num_classes=10
        ).to(device)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # 加载检查点
    checkpoint_path = "/share/project/yuqi.wang/OmniSim/model_checkpoint_epoch_20.pth"  # 指定要加载的检查点路径
    model = load_model(checkpoint_path, model, device)

    RF = FlowMatching(model)

    # 创建数据加载器（仅作为示例，您可以根据需要调整数据集和批次大小）
    dataset = fdatasets(root="/share/project/yuqi.wang/datasets/general", train=False, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # 进行推断
    gif = inference(RF, dataloader, num_samples=16)

    # 保存生成的 GIF
    save_gif(gif, "generated_samples.gif")
