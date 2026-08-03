import os
import torch
import torchvision.models as models
from ultralytics import YOLO

def convert_yolo():
    print("Converting YOLOv11 to ONNX...")
    model = YOLO("yolo11n.pt")
    # Export the model
    onnx_path = model.export(format="onnx")
    print(f"YOLOv11 ONNX exported to: {onnx_path}")

def convert_resnet():
    print("Converting ResNet-18 classifier to ONNX...")
    model_path = "model/switch_box_classifier.pt"
    
    # Try 5 classes first, then 2 classes
    num_classes = 5
    state_dict = torch.load(model_path, map_location="cpu")
    
    # Auto-detect class count from fc weights shape
    if "fc.weight" in state_dict:
        num_classes = state_dict["fc.weight"].shape[0]
        print(f"Detected {num_classes} classes in classifier weight file.")
    
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(state_dict)
    model.eval()
    
    # Dummy input representing a batch of 1 RGB image of size 224x224
    dummy_input = torch.randn(1, 3, 224, 224)
    
    os.makedirs("model", exist_ok=True)
    onnx_path = "model/switch_box_classifier.onnx"
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print(f"ResNet-18 ONNX exported to: {onnx_path}")

if __name__ == "__main__":
    convert_yolo()
    convert_resnet()
