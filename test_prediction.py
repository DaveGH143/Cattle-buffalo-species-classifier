


import torch
from ml.src.inference.predictor import CattlePredictor

checkpoint_path = "ml/artifacts/checkpoints/resnet_best.pth"

predictor = CattlePredictor(
    checkpoint_path=checkpoint_path
)

image_path = input("Enter image path: ")

result = predictor.predict(image_path, top_k=3)

print("\n========== PREDICTION ==========")
print("Predicted Breed:", result["predicted_breed"])
print("Confidence:", f'{result["confidence"]:.2%}')

print("\nTop 3 Predictions:")

for item in result["top_k"]:
    print(item)

print("================================")
