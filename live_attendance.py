import cv2
import numpy as np
import os
from insightface.app import FaceAnalysis
from utils import cosine_similarity

# ---------------- CONFIG ----------------
THRESHOLD = 0.5
marked_present = set()
# ----------------------------------------

# Load registered embeddings
known_faces = {}
for file in os.listdir("embeddings"):
    if file.endswith(".npy"):
        name = file.replace(".npy", "")
        known_faces[name] = np.load(f"embeddings/{file}")

print(f"[INFO] Loaded {len(known_faces)} registered faces")

# Load InsightFace model
app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        emb = face.embedding

        best_score = 0
        best_name = "Unknown"

        # Find best match for THIS face
        for name, db_emb in known_faces.items():
            score = cosine_similarity(emb, db_emb)
            if score > best_score:
                best_score = score
                best_name = name

        # Decide identity
        if best_score > THRESHOLD:
            identity = f"{best_name} (Present)"

            # Mark attendance only once
            if best_name not in marked_present:
                marked_present.add(best_name)
                print(f"[ATTENDANCE] {best_name} marked present")

        else:
            identity = "Unknown"

        # Draw bounding box
        x1, y1, x2, y2 = map(int, face.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            identity,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Live Attendance", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()