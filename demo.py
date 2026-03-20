# Code from https://huggingface.co/py-feat/retinaface
import json
import os

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

from src.Retinaface_model import RetinaFace, postprocess_retinaface

device = "cpu"

# Download Model Weights and Config File
face_config_file = hf_hub_download(
    repo_id="py-feat/retinaface",
    filename="config.json",
)
with open(face_config_file) as f:
    face_config = json.load(f)

face_model_file = hf_hub_download(
    repo_id="py-feat/retinaface",
    filename="mobilenet0.25_Final.pth",
)
face_checkpoint = torch.load(face_model_file, map_location=device, weights_only=True)
face_detector = RetinaFace(cfg=face_config, phase="test")
face_detector.load_state_dict(face_checkpoint)
face_detector.eval()
face_detector.to(device)

# Run Inference
# frame = Image.open(os.path.join(get_test_data_path(), "multi_face.jpg"))
# single_frame = torch.sub(frame, convert_color_vector_to_tensor(np.array([123, 117, 104])))
pil_img = Image.open("data/multi_face.jpg")
tfm = transforms.Compose(
    [
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)
img: torch.Tensor = tfm(pil_img)
img = img.unsqueeze(0)  # Add batch dimension
predicted_locations, predicted_scores, predicted_landmarks = face_detector.forward(img.to(device))
face_output = postprocess_retinaface(
    predicted_locations, predicted_scores, predicted_landmarks, face_config, img, device=device
)
# TODO: Check why the output tensors are currently empty
print(face_output)
