import face_recognition
import cv2
import numpy as np
import os

FACES_FILE = "trusted_faces.npy"

def add_face():
    user_name = input("Enter your name: ").strip()
    if not user_name:
        print("Name cannot be empty!")
        return

    cap = cv2.VideoCapture(0)
    print("Please look at the camera. Press 's' to save your face, or 'q' to quit.")
    saved = False
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow("Press 's' to save your face, 'q' to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb)
            if not encodings:
                print("No face detected! Please try again.")
                continue
            new_face = {
                "name": user_name,
                "encoding": encodings[0]
            }
            if os.path.exists(FACES_FILE):
                faces = list(np.load(FACES_FILE, allow_pickle=True))
            else:
                faces = []
            faces.append(new_face)
            np.save(FACES_FILE, faces)
            print(f"Face for '{user_name}' saved successfully!")
            saved = True
            break
        elif key == ord('q'):
            print("Quitting without saving.")
            break
    cap.release()
    cv2.destroyAllWindows()
    if not saved:
        print("No face was saved.")

if __name__ == "__main__":
    add_face()