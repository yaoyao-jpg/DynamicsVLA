import argparse
import os
import numpy as np
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid
from tqdm import tqdm
import torch
from dit import DiT_Llama
from policy_head.flow_matching import FlowMatching
from policy_head.moe_experts import Emu3Experts

if __name__ == "__main__":
    # train class conditional RF on mnist.
    parser = argparse.ArgumentParser(description="flow matching 2D image training")
    parser.add_argument("--dataset_name", type=str, default="mnist", help="dataset name", choices=["mnist", "cifar"])
    parser.add_argument("--log_dir", type=str, default="/share/project/yuqi.wang/OmniSim/logs/flow", help="Directory to save logs and models")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    args = parser.parse_args()

    base_model = Emu3Experts
    assert base_model in [DiT_Llama, Emu3Experts]
    # Create log directory if it doesn't exist
    os.makedirs(args.log_dir, exist_ok=True)

    if args.dataset_name == "cifar":
        fdatasets = datasets.CIFAR10
        img_size = 32
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.RandomCrop(img_size),
                transforms.RandomHorizontalFlip(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        channels = 3
        model = base_model(
            channels, img_size, dim=256, n_layers=10, n_heads=8, num_classes=10
        ).cuda()

    elif args.dataset_name == "mnist":
        fdatasets = datasets.MNIST
        img_size = 28
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )
        channels = 1
        model = base_model(
            channels, img_size, dim=128, n_layers=6, n_heads=4, num_classes=10
        ).cuda()

    model_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of parameters: {model_size}, {model_size / 1e6}M")

    rf = FlowMatching(model, sample_method="uniform")
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    criterion = torch.nn.MSELoss()

    dataset = fdatasets(root="/share/project/yuqi.wang/datasets/general", train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True, drop_last=True)

    # Create a log file to store the training losses
    log_file = os.path.join(args.log_dir, "training_log.txt")
    with open(log_file, "w") as f:
        f.write("Epoch\tAverage Loss\n")

    for epoch in range(args.epochs):
        lossbin = {i: 0 for i in range(10)}
        losscnt = {i: 1e-6 for i in range(10)}
        total_loss = 0  # 用来计算每个 epoch 的总损失
        num_samples = 0  # 用来计算每个 epoch 的样本数量

        for i, (x, c) in tqdm(enumerate(dataloader)):
            x, c = x.cuda(), c.cuda()
            optimizer.zero_grad()
            loss, blsct = rf.forward(x, c)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)  # 累加损失
            num_samples += x.size(0)  # 累加样本数量

            # count based on t
            for t, l in blsct:
                lossbin[int(t * 10)] += l
                losscnt[int(t * 10)] += 1

        avg_loss = total_loss / num_samples  # 计算每个 epoch 的平均损失

        # log for each epoch to the log file
        with open(log_file, "a") as f:
            f.write(f"{epoch}\t{avg_loss}\n")

        print(f"Epoch: {epoch}, Average Loss: {avg_loss}")
        for i in range(10):
            print(f"Epoch: {epoch}, {i} range loss: {lossbin[i] / losscnt[i]}")

        rf.model.eval()
        if epoch % 10 == 0:
            with torch.no_grad():
                cond = torch.arange(0, 16).cuda() % 10
                uncond = torch.ones_like(cond) * 10

                init_noise = torch.randn(16, channels, 28, 28).cuda()
                images = rf.sample(init_noise, cond, uncond)
                # image sequences to gif
                gif = []
                for image in images:
                    # unnormalize
                    image = image * 0.5 + 0.5
                    image = image.clamp(0, 1)
                    x_as_image = make_grid(image.float(), nrow=4)
                    img = x_as_image.permute(1, 2, 0).cpu().numpy()
                    img = (img * 255).astype(np.uint8)
                    gif.append(Image.fromarray(img))

                gif[0].save(
                    os.path.join(args.log_dir, f"sample_{epoch}.gif"),
                    save_all=True,
                    append_images=gif[1:],
                    duration=100,
                    loop=0,
                )

                last_img = gif[-1]
                last_img.save(os.path.join(args.log_dir, f"sample_{epoch}_last.png"))
            
            checkpoint_path = os.path.join(args.log_dir, f"model_checkpoint_epoch_{epoch}.pth")
            torch.save(rf.model.state_dict(), checkpoint_path)
        elif epoch == args.epochs - 1:
            with torch.no_grad():
                cond = torch.arange(0, 16).cuda() % 10
                uncond = torch.ones_like(cond) * 10

                init_noise = torch.randn(16, channels, 28, 28).cuda()
                images = rf.sample(init_noise, cond, uncond)
                # image sequences to gif
                gif = []
                for image in images:
                    # unnormalize
                    image = image * 0.5 + 0.5
                    image = image.clamp(0, 1)
                    x_as_image = make_grid(image.float(), nrow=4)
                    img = x_as_image.permute(1, 2, 0).cpu().numpy()
                    img = (img * 255).astype(np.uint8)
                    gif.append(Image.fromarray(img))

                gif[0].save(
                    os.path.join(args.log_dir, f"sample_{epoch}.gif"),
                    save_all=True,
                    append_images=gif[1:],
                    duration=100,
                    loop=0,
                )

                last_img = gif[-1]
                last_img.save(os.path.join(args.log_dir, f"sample_{epoch}_last.png"))
            checkpoint_path = os.path.join(args.log_dir, f"model_checkpoint_final.pth")
            torch.save(rf.model.state_dict(), checkpoint_path)

        rf.model.train()

