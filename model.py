from transformers import pipeline

class VisionModel:
    def __init__(self):
        self.classifier = pipeline(
            "image-classification",
            model="google/vit-base-patch16-224",
            device=-1
        )

    def predict(self, image):
        return self.classifier(image, top_k=3)
