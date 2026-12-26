# 11. Model Architecture
**RiceLeaf-LiteCNN** (about 0.2 M parameters at 5 classes; the exact number is stored in `metadata.json`):
`Rescaling(1/255)` → Conv3×3(24, s2)-BN-ReLU → Conv3×3(32)-BN-ReLU → 4 stages, each = depthwise-separable *down* block (stride 2, projection shortcut) + depthwise-separable *residual* block, with 48, 64, 128, 192 filters → Conv1×1(256)-BN-ReLU (**Grad-CAM layer**, 7×7) → GlobalAveragePooling → Dropout(0.3) → Dense(5) → Softmax.
The reference paper's model has approximately 0.17 M parameters; ours is a related but different, modernised design and is not claimed to be identical.

**MobileNetV3** (Small by default, Large optional) and **EfficientNetB0**: Keras applications without the classification top, ImageNet weights, followed by GlobalAveragePooling → Dropout → Dense → Softmax. Parameter counts are measured at build time and shown in the dashboard.
