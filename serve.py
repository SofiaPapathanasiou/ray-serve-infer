from ray import serve

from io import BytesIO
from PIL import Image
from starlette.requests import Request
from typing import Dict

import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights


@serve.deployment
class ImageModel:
    def __init__(self):
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT).eval()
        self.preprocessor = transforms.Compose(
            [
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Lambda(lambda t: t[:3, ...]),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    async def __call__(self, starlette_request: Request) -> Dict:
        image_payload_bytes = await starlette_request.body()
        pil_image = Image.open(BytesIO(image_payload_bytes)).convert("RGB")

        input_tensor = torch.cat(
            [self.preprocessor(pil_image).unsqueeze(0)]
        )

        with torch.no_grad():
            output_tensor = self.model(input_tensor)

        return {"class_index": int(torch.argmax(output_tensor[0]))}


app = ImageModel.bind()
