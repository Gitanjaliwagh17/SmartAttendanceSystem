
from insightface.app import FaceAnalysis

print("Loading InsightFace...")

app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=-1, det_size=(640, 640))

print("Model loaded successfully!")
print("Detection model:", app.models["detection"].__class__.__name__)
print("Available models:", list(app.models.keys()))
