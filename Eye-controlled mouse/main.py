import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time
import threading
import face_recognition
import sys
import os
import tkinter as tk
from tkinter import messagebox, simpledialog
from tkinter import ttk

# --- إعداد المتغيرات الافتراضية ---
defaults = {
    'scaling_factor': 1,
    'movement_multiplier': 2,
    'smooth_factor': 0.7,
    'click_threshold': 0.15,
    'ear_threshold': 0.22,
}

settings = defaults.copy()

FACES_FILE = "trusted_faces.npy"

# --- نافذة إضافة وجه جديد ---
def add_face_window():
    cap = cv2.VideoCapture(0)
    messagebox.showinfo("إضافة وجه جديد", "سيتم التقاط صورة لوجهك الآن. الرجاء النظر للكاميرا.")
    for _ in range(30):
        ret, frame = cap.read()
    cap.release()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)
    if not encodings:
        messagebox.showerror("خطأ", "لم يتم الكشف عن وجه! حاول مرة أخرى في إضاءة جيدة.")
        return
    name = simpledialog.askstring("اسم المستخدم", "أدخل اسمك:")
    if not name:
        messagebox.showerror("خطأ", "يجب إدخال اسم.")
        return
    face_data = {"name": name, "encoding": encodings[0]}
    if os.path.exists(FACES_FILE):
        faces = list(np.load(FACES_FILE, allow_pickle=True))
    else:
        faces = []
    faces.append(face_data)
    np.save(FACES_FILE, faces)
    messagebox.showinfo("تمت الإضافة", f"تمت إضافة {name} بنجاح!")

# --- نافذة الإعدادات ---
def settings_window():
    win = tk.Toplevel()
    win.title("الإعدادات")
    win.geometry("400x400")
    entries = {}
    def save_settings():
        for key in entries:
            try:
                val = float(entries[key].get())
                settings[key] = val
            except ValueError:
                messagebox.showerror("خطأ", f"القيمة غير صحيحة لـ {key}")
                return
        messagebox.showinfo("تم الحفظ", "تم حفظ الإعدادات بنجاح!")
        win.destroy()
    row = 0
    for key, val in settings.items():
        tk.Label(win, text=key, font=("Arial", 12)).grid(row=row, column=0, pady=10, padx=10)
        entry = tk.Entry(win)
        entry.insert(0, str(val))
        entry.grid(row=row, column=1, pady=10, padx=10)
        entries[key] = entry
        row += 1
    tk.Button(win, text="حفظ", command=save_settings, font=("Arial", 12)).grid(row=row, column=0, columnspan=2, pady=20)

# --- نافذة الترحيب ---
def welcome_window():
    root = tk.Tk()
    root.title("Eye Control App")
    root.geometry("400x400")
    tk.Label(root, text="مرحباً بك في تطبيق التحكم بالعين", font=("Arial", 16)).pack(pady=30)
    tk.Button(root, text="إضافة وجهي للأوجه المصرح بها", font=("Arial", 12), width=30, command=add_face_window).pack(pady=15)
    tk.Button(root, text="تغيير الإعدادات", font=("Arial", 12), width=30, command=settings_window).pack(pady=15)
    def start_eye_control():
        root.destroy()
        run_eye_control()
    tk.Button(root, text="بدء تشغيل التحكم عن طريق العين", font=("Arial", 12), width=30, command=start_eye_control).pack(pady=30)
    root.mainloop()

# --- التحقق من الوجه المصرح به ---
def is_trusted_face():
    if not os.path.exists(FACES_FILE):
        messagebox.showerror("Authentication Error", "No trusted faces found! Please add trusted faces first.")
        sys.exit()
    cap = cv2.VideoCapture(0)
    print("Please look at the camera for authentication...")
    for _ in range(30):
        ret, frame = cap.read()
    cap.release()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb)
    if not encodings:
        messagebox.showerror("Authentication Error", "No face detected! Please ensure good lighting and try again.")
        sys.exit()
    trusted_faces = np.load(FACES_FILE, allow_pickle=True)
    for face in trusted_faces:
        match = face_recognition.compare_faces([face["encoding"]], encodings[0], tolerance=0.5)
        if match[0]:
            print(f"Access granted. Welcome, {face['name']}!")
            return face['name']
    messagebox.showerror("Access Denied", "Access denied. You are not an authorized user.")
    return None

# --- كود التحكم بالعين (OpenCV) ---
def run_eye_control():
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    screen_width, screen_height = pyautogui.size()
    prev_left_eye_x, prev_left_eye_y = None, None
    prev_right_eye_x, prev_right_eye_y = None, None
    scaling_factor = settings['scaling_factor']
    movement_multiplier = settings['movement_multiplier']
    smooth_factor = settings['smooth_factor']
    current_mouse_x, current_mouse_y = pyautogui.position()
    calibrated = False
    calibration_frames = []
    base_left_eye_x, base_left_eye_y = None, None
    base_right_eye_x, base_right_eye_y = None, None
    ear_threshold = settings['ear_threshold']
    consecutive_blink_frames = 5
    consecutive_blink_frames_count = 0
    blink_start_time = None
    blink_min_duration = 0.2
    blink_max_duration = 1.0
    click_hold = False
    click_threshold = settings['click_threshold']
    click_frames = 0
    click_required_frames = 3
    open_eye_threshold = 0.20
    open_eye_frames = 0
    open_eye_required_frames = 2
    ear_buffer = []
    ear_buffer_size = 5
    cv2.namedWindow("Eye Controlled Mouse", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Eye Controlled Mouse", 800, 600)
    gui_background = np.zeros((600, 800, 3), dtype=np.uint8)
    authorized_user = is_trusted_face()
    if authorized_user is None:
        sys.exit()
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        gui_frame = gui_background.copy()
        video_border_color = (255, 255, 255)
        if not calibrated:
            video_border_color = (0, 255, 255)
        elif click_hold:
            video_border_color = (0, 0, 255)
        elif consecutive_blink_frames_count > 0:
            video_border_color = (255, 0, 255)
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                left_eye_top = face_landmarks.landmark[159]
                left_eye_bottom = face_landmarks.landmark[145]
                left_eye_left = face_landmarks.landmark[263]
                left_eye_right = face_landmarks.landmark[362]
                right_eye_top = face_landmarks.landmark[386]
                right_eye_bottom = face_landmarks.landmark[374]
                right_eye_left = face_landmarks.landmark[133]
                right_eye_right = face_landmarks.landmark[130]
                def calculate_ear(top, bottom, left, right):
                    height = np.linalg.norm(np.array([top.x, top.y]) - np.array([bottom.x, bottom.y]))
                    width = np.linalg.norm(np.array([left.x, left.y]) - np.array([right.x, right.y]))
                    return height / (2.0 * width)
                left_ear = calculate_ear(left_eye_top, left_eye_bottom, left_eye_left, left_eye_right)
                right_ear = calculate_ear(right_eye_top, right_eye_bottom, right_eye_left, right_eye_right)
                ear = (left_ear + right_ear) / 2.0
                ear_buffer.append(ear)
                if len(ear_buffer) > ear_buffer_size:
                    ear_buffer.pop(0)
                average_ear = sum(ear_buffer) / len(ear_buffer)
                if average_ear <= click_threshold:
                    click_frames += 1
                    if click_frames >= click_required_frames and not click_hold:
                        click_hold = True
                        pyautogui.mouseDown()
                        print("Click started!")
                else:
                    if click_hold:
                        click_hold = False
                        pyautogui.mouseUp()
                        print("Click released!")
                    click_frames = 0
                if average_ear < ear_threshold:
                    if blink_start_time is None:
                        blink_start_time = time.time()
                    consecutive_blink_frames_count += 1
                else:
                    consecutive_blink_frames_count = 0
                    blink_start_time = None
                img_h, img_w, _ = frame.shape
                left_eye_x = int(face_landmarks.landmark[468].x * img_w)
                left_eye_y = int(face_landmarks.landmark[468].y * img_h)
                right_eye_x = int(face_landmarks.landmark[473].x * img_w)
                right_eye_y = int(face_landmarks.landmark[473].y * img_h)
                cv2.circle(frame, (left_eye_x, left_eye_y), 5, (0, 255, 0), -1)
                cv2.circle(frame, (right_eye_x, right_eye_y), 5, (0, 255, 0), -1)
                if not calibrated:
                    calibration_frames.append((left_eye_x, left_eye_y, right_eye_x, right_eye_y))
                    if len(calibration_frames) >= 30:
                        base_left_eye_x = int(np.mean([x[0] for x in calibration_frames]))
                        base_left_eye_y = int(np.mean([x[1] for x in calibration_frames]))
                        base_right_eye_x = int(np.mean([x[2] for x in calibration_frames]))
                        base_right_eye_y = int(np.mean([x[3] for x in calibration_frames]))
                        calibrated = True
                        print("Calibration complete!")
                if calibrated:
                    delta_left_eye_x = left_eye_x - base_left_eye_x
                    delta_left_eye_y = left_eye_y - base_left_eye_y
                    delta_right_eye_x = right_eye_x - base_right_eye_x
                    delta_right_eye_y = right_eye_y - base_right_eye_y
                    center_x = (delta_left_eye_x + delta_right_eye_x) // 2
                    center_y = (delta_left_eye_y + delta_right_eye_y) // 2
                    dx = int(center_x / scaling_factor) * movement_multiplier * -1
                    dy = int(center_y / scaling_factor) * movement_multiplier
                    new_mouse_x = int(current_mouse_x + dx * smooth_factor)
                    new_mouse_y = int(current_mouse_y + dy * smooth_factor)
                    new_mouse_x = max(0, min(screen_width, new_mouse_x))
                    new_mouse_y = max(0, min(screen_height, new_mouse_y))
                    pyautogui.moveTo(new_mouse_x, new_mouse_y)
                    current_mouse_x, current_mouse_y = new_mouse_x, new_mouse_y
        video_frame = cv2.resize(frame, (400, 300))
        cv2.rectangle(video_frame, (0,0), (399,299), video_border_color, 4)
        gui_frame[50:350, 50:450] = video_frame
        status_y = 400
        cv2.putText(gui_frame, f"Click: {'Held' if click_hold else 'Released'}", (50, status_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(gui_frame, f"EAR: {average_ear:.2f}", (50, status_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if not calibrated:
            cv2.putText(gui_frame, "Calibrating...", (50, status_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            cv2.putText(gui_frame, "Calibrated", (50, status_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(gui_frame, f"Welcome, {authorized_user}!", (500, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        instructions = [
            "Instructions:",
            "1. Move your eyes to control the mouse cursor.",
            "2. Close your eyes to click and hold.",
            "3. Open your eyes to release the click.",
            "4. Press 'q' to quit the program."
        ]
        for i, text in enumerate(instructions):
            cv2.putText(gui_frame, text, (500, 100 + i*40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Eye Controlled Mouse", gui_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

# --- تشغيل البرنامج ---
if __name__ == "__main__":
    welcome_window()