import os
import cv2
import numpy as np
import face_recognition
from datetime import datetime
import csv
from PIL import Image, ImageTk
import tkinter as tk

path = 'images'
images = []
known_names = []
known_ids = []
known_files = []

for filename in os.listdir(path):
    img = cv2.imread(f'{path}/{filename}')
    images.append(img)
    name = os.path.splitext(filename)[0]
    split_data = name.split("_")
    if len(split_data) >= 3:
        known_names.append(split_data[0])
        known_ids.append(split_data[2])
        known_files.append(f'{path}/{filename}')
    else:
        known_names.append(name)
        known_ids.append("Unknown")
        known_files.append(f'{path}/{filename}')

def encode_faces(images):
    encode_list = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)
        if encode:
            encode_list.append(encode[0])
    return encode_list

known_encodings = encode_faces(images)

if not os.path.exists("attendance.csv"):
    with open("attendance.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "ID", "Time"])

attendance_set = set()

def mark_attendance(name, id_value):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    filename = 'attendance.csv'
    already_marked = False

    if os.path.exists(filename):
        with open(filename, 'r') as f:
            reader = csv.reader(f)
            next(reader) 
            for row in reader:
                if len(row) >= 3 and row[0] == name and row[1] == id_value and row[2].startswith(date_str):
                    already_marked = True
                    break

    if not already_marked:
        with open(filename, 'a', newline='') as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(['Name', 'ID', 'Timestamp'])  
            writer.writerow([name, id_value, f"{date_str} {time_str}"])
            print(f"✅ Attendance marked for {name} at {now.strftime('%Y-%m-%d %H:%M:%S')}")
        update_attendance_list()  


window = tk.Tk()
window.title("Face Recognition Attendance System")

video_label = tk.Label(window)
video_label.grid(row=0, column=0)

info_frame = tk.Frame(window)
info_frame.grid(row=0, column=1, padx=10)

captured_face_label = tk.Label(info_frame)
captured_face_label.pack()

name_label = tk.Label(info_frame, text="Name: ", font=('Arial', 14))
name_label.pack()
id_label = tk.Label(info_frame, text="ID: ", font=('Arial', 14))
id_label.pack()
status_label = tk.Label(info_frame, text="Status: ", font=('Arial', 14))
status_label.pack()

attendance_list_label = tk.Label(info_frame, text="Today's Attendance", font=('Arial', 12, 'bold'))
attendance_list_label.pack(pady=(10, 0))

attendance_text = tk.Text(info_frame, width=30, height=10, font=('Arial', 10))
attendance_text.pack()

def update_attendance_list():
    attendance_text.delete('1.0', tk.END)
    today = datetime.now().strftime("%Y-%m-%d")
    seen = set()

    if os.path.exists("attendance.csv"):
        with open("attendance.csv", "r") as file:
            reader = csv.reader(file)
            next(reader)  
            for row in reader:
                if len(row) >= 3 and row[2].startswith(today):
                    entry = f"{row[0]} (ID: {row[1]})"
                    if entry not in seen:
                        attendance_text.insert(tk.END, entry + "\n")
                        seen.add(entry)

cap = cv2.VideoCapture(0)

def update_frame():
    ret, frame = cap.read()
    if not ret:
        return

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    faces_cur_frame = face_recognition.face_locations(rgb_small_frame)
    encodes_cur_frame = face_recognition.face_encodings(rgb_small_frame, faces_cur_frame)

    name = "Unknown"
    id_value = "Unknown"
    status = "Not Marked"
    matched_image_path = None

    for encode_face, face_loc in zip(encodes_cur_frame, faces_cur_frame):
        matches = face_recognition.compare_faces(known_encodings, encode_face)
        face_dis = face_recognition.face_distance(known_encodings, encode_face)
        match_index = np.argmin(face_dis)

        if matches[match_index]:
            name = known_names[match_index]
            id_value = known_ids[match_index]
            matched_image_path = known_files[match_index]
            mark_attendance(name, id_value)
            status = "Present"
            break

    name_label.config(text=f"Name: {name}")
    id_label.config(text=f"ID: {id_value}")
    status_label.config(text=f"Status: {status}")

    if matched_image_path and os.path.exists(matched_image_path):
        img = Image.open(matched_image_path).resize((200, 200))
        imgtk = ImageTk.PhotoImage(image=img)
        captured_face_label.imgtk = imgtk
        captured_face_label.configure(image=imgtk)
    else:
        blank = Image.new('RGB', (200, 200), color='gray')
        imgtk = ImageTk.PhotoImage(image=blank)
        captured_face_label.imgtk = imgtk
        captured_face_label.configure(image=imgtk)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)
    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    window.after(10, update_frame)

update_attendance_list()
update_frame()
window.mainloop()
cap.release()
cv2.destroyAllWindows()
