import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# Load model
model = fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()

# Dummy input image (3 x 300 x 400)
image = torch.rand(3, 300, 400)

# Run inference
with torch.no_grad():
    prediction = model([image])

print(prediction)