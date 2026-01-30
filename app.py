"""
Ocular Disease Prediction Flask Application
Uses DPLANet model (ConvNeXt backbone) for multi-label classification
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64

app = Flask(__name__)

# ---------------- CONFIG ----------------
class Config:
    IMG_SIZE = 384
    NUM_CLASSES = 8
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_dpla_convnext.pth")

# Disease names matching training order
DISEASES = ['Normal', 'Diabetes', 'Glaucoma', 'Cataract', 'AMD', 'Hypertension', 'Myopia', 'Other']

# ---------------- ATTENTION BLOCKS ----------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_planes, in_planes // ratio),
            nn.ReLU(),
            nn.Linear(in_planes // ratio, in_planes),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg, mx], dim=1)
        return self.sigmoid(self.conv(x))


# ---------------- DPLA NETWORK ----------------
class DPLANet(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()

        # Backbone
        backbone = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.in_channels = 1024

        # Dual Path
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        self.lesion_path = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels, 3, padding=1),
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU()
        )

        # Attention
        self.channel_att = ChannelAttention(self.in_channels)
        self.spatial_att = SpatialAttention()

        # Disease-specific heads
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.in_channels * 2, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, 1)
            ) for _ in range(num_classes)
        ])

    def forward(self, x):
        feat = self.features(x)

        # Global path
        global_feat = self.global_pool(feat).flatten(1)

        # Lesion path + attention
        lesion = self.lesion_path(feat)
        lesion = self.channel_att(lesion)
        lesion = lesion * self.spatial_att(lesion)
        lesion_feat = self.global_pool(lesion).flatten(1)

        # Fusion
        fused = torch.cat([global_feat, lesion_feat], dim=1)

        # Disease-specific outputs
        outputs = [head(fused) for head in self.heads]
        return torch.cat(outputs, dim=1)


# ---------------- MODEL LOADING ----------------
print(f"🔄 Loading model on {Config.DEVICE}...")
model = DPLANet(Config.NUM_CLASSES).to(Config.DEVICE)
model.load_state_dict(torch.load(Config.MODEL_PATH, map_location=Config.DEVICE, weights_only=True))
model.eval()
print("✅ Model loaded successfully!")

# Image transforms (same as test.py)
transform = transforms.Compose([
    transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        # Read and transform image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(Config.DEVICE)
        
        # Predict
        with torch.no_grad():
            logits = model(img_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        
        # Build results
        results = []
        for disease, prob in zip(DISEASES, probs):
            results.append({
                'disease': disease,
                'probability': float(prob),
                'percentage': f"{prob * 100:.1f}%"
            })
        
        # Sort by probability (descending)
        results.sort(key=lambda x: x['probability'], reverse=True)
        
        return jsonify({
            'success': True,
            'predictions': results
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
