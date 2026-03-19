import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# Load model
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Load image
image = Image.open("test.jpg").convert("RGB")

# Transform
transform = T.Compose([
    T.ToTensor()
])
image = transform(image)

# Predict
with torch.no_grad():
    predictions = model([image])

# Print results
for pred in predictions:
    print("Boxes:", pred['boxes'])
    print("Labels:", pred['labels'])
    print("Scores:", pred['scores'])