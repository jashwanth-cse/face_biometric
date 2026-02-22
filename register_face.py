import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis

# Create embeddings folder
os.makedirs("embeddings", exist_ok=True)

# Load InsightFace model
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))

# Ask for person name
person_name = input("Enter person name (no spaces): ").strip()

cap = cv2.VideoCapture(0)

print("[INFO] Look straight at the camera. Press ESC to cancel.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    if len(faces) == 1:
        face = faces[0]
        embedding = face.embedding

        # Save embedding
        save_path = f"embeddings/{person_name}.npy"
        np.save(save_path, embedding)

        print(f"[SUCCESS] Face registered for: {person_name}")
        break

    elif len(faces) > 1:
        cv2.putText(frame, "Multiple faces detected!",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 2)

    cv2.imshow("Register Face", frame)

    if cv2.waitKey(1) == 27:  # ESC
        print("[CANCELLED]")
        break

cap.release()
cv2.destroyAllWindows()