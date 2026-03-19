import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from dataset import PennFudanDataset


def main():
    print("🚀 Script started")

    # Load dataset
    dataset_path = "PennFudanPed"
    dataset = PennFudanDataset(dataset_path, transforms=ToTensor())

    print("📦 Dataset size:", len(dataset))

    if len(dataset) == 0:
        print("❌ Dataset not loaded. Check path.")
        return

    # DataLoader
    data_loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=lambda x: tuple(zip(*x))
    )

    print("✅ DataLoader ready")

    # Load model
    print("🧠 Loading model...")
    model = fasterrcnn_resnet50_fpn(pretrained=True)

    # Modify classifier
    num_classes = 2
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )

    # Device (force CPU for stability)
    device = torch.device("cpu")
    model.to(device)

    print("⚙️ Model ready on CPU")

    # Optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9)

    # Training loop
    num_epochs = 2

    print("🏁 Starting training...\n")

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        print(f"🔁 Epoch {epoch+1} started")

        for i, (images, targets) in enumerate(data_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()

            if i % 10 == 0:
                print(f"   Batch {i}, Loss: {losses.item():.4f}")

        print(f"✅ Epoch {epoch+1} completed, Total Loss: {total_loss:.4f}\n")

    print("🎉 Training finished successfully!")


if __name__ == "__main__":
    main()