import cv2
import os
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, render_template, redirect, url_for, jsonify, send_file
from datetime import date, datetime
from sklearn.neighbors import KNeighborsClassifier

app = Flask(__name__)
NIMGS = 10
IMG_SIZE = (50, 50)

def today_str():
    return date.today().strftime("%m_%d_%y")

def today_disp():
    return date.today().strftime("%d-%B-%Y")

def today_day():
    return date.today().strftime("%A")

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_detector = cv2.CascadeClassifier(CASCADE_PATH)

for d in ["Attendance", "static", "static/faces"]:
    os.makedirs(d, exist_ok=True)

attendance_csv = f"Attendance/Attendance-{today_str()}.csv"
if not os.path.isfile(attendance_csv):
    with open(attendance_csv, "w") as f:
        f.write("Name,Roll,Date,Day,Time\n")

MODEL_PATH = "static/face_recognition_model.pkl"


def total_registered():
    return len(os.listdir("static/faces"))


def extract_faces(img):
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(20, 20))
        return faces if len(faces) else []
    except Exception:
        return []


def identify_face(face_array):
    model = joblib.load(MODEL_PATH)
    return model.predict(face_array)


def train_model():
    faces, labels = [], []
    for user in os.listdir("static/faces"):
        user_dir = f"static/faces/{user}"
        for img_name in os.listdir(user_dir):
            img = cv2.imread(f"{user_dir}/{img_name}")
            if img is None:
                continue
            resized = cv2.resize(img, IMG_SIZE)
            faces.append(resized.ravel())
            labels.append(user)
    if not faces:
        return
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(np.array(faces), labels)
    joblib.dump(knn, MODEL_PATH)


def extract_attendance():
    csv_path = f"Attendance/Attendance-{today_str()}.csv"
    df = pd.read_csv(csv_path)
    names = df["Name"].tolist()
    rolls = df["Roll"].tolist()
    dates = df["Date"].tolist() if "Date" in df.columns else [today_disp()]*len(names)
    days  = df["Day"].tolist()  if "Day"  in df.columns else [today_day()]*len(names)
    times = df["Time"].tolist()
    return names, rolls, dates, days, times, len(df)


def add_attendance(name):
    username, userid = name.rsplit("_", 1)
    now = datetime.now()
    current_time = now.strftime("%I:%M:%S %p")
    current_date = now.strftime("%d-%B-%Y")
    current_day  = now.strftime("%A")
    df = pd.read_csv(f"Attendance/Attendance-{today_str()}.csv")
    if int(userid) not in df["Roll"].tolist():
        with open(f"Attendance/Attendance-{today_str()}.csv", "a") as f:
            f.write(f"\n{username},{userid},{current_date},{current_day},{current_time}")
        return True
    return False


def get_all_users():
    userlist = os.listdir("static/faces")
    names, rolls = [], []
    for u in userlist:
        parts = u.rsplit("_", 1)
        names.append(parts[0])
        rolls.append(parts[1] if len(parts) > 1 else "?")
    return userlist, names, rolls, len(userlist)


def delete_folder(path):
    for f in os.listdir(path):
        os.remove(os.path.join(path, f))
    os.rmdir(path)


@app.route("/")
def home():
    names, rolls, dates, days, times, l = extract_attendance()
    return render_template("home.html",
        names=names, rolls=rolls, dates=dates,
        days=days, times=times, l=l,
        totalreg=total_registered(),
        datetoday2=today_disp(),
        mess=None)


@app.route("/listusers")
def listusers():
    userlist, names, rolls, l = get_all_users()
    return render_template("listusers.html",
        userlist=userlist, names=names, rolls=rolls, l=l,
        totalreg=total_registered(),
        datetoday2=today_disp())


@app.route("/deleteuser")
def deleteuser():
    duser = request.args.get("user")
    folder = f"static/faces/{duser}"
    if os.path.isdir(folder):
        delete_folder(folder)
    if not os.listdir("static/faces") and os.path.isfile(MODEL_PATH):
        os.remove(MODEL_PATH)
    else:
        try:
            train_model()
        except Exception:
            pass
    return redirect(url_for("listusers"))


@app.route("/start", methods=["GET"])
def start():
    names, rolls, dates, days, times, l = extract_attendance()
    if not os.path.isfile(MODEL_PATH):
        return render_template("home.html",
            names=names, rolls=rolls, dates=dates,
            days=days, times=times, l=l,
            totalreg=total_registered(),
            datetoday2=today_disp(),
            mess="No trained model found. Please register a user first.")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return render_template("home.html",
            names=names, rolls=rolls, dates=dates,
            days=days, times=times, l=l,
            totalreg=total_registered(),
            datetoday2=today_disp(),
            mess="Could not open webcam. Check camera connection.")

    identified_users = set()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        faces = extract_faces(frame)
        for (x, y, w, h) in faces:
            face_img = cv2.resize(frame[y:y+h, x:x+w], IMG_SIZE)
            person = identify_face(face_img.reshape(1, -1))[0]
            was_added = add_attendance(person)
            identified_users.add(person)
            color = (0, 200, 0) if was_added else (200, 200, 0)
            label = person.rsplit("_", 1)[0]
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.rectangle(frame, (x, y-40), (x+w, y), color, -1)
            cv2.putText(frame, label, (x+5, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Press ESC to stop",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        cv2.imshow("Attendance - Press ESC to stop", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    names, rolls, dates, days, times, l = extract_attendance()
    return render_template("home.html",
        names=names, rolls=rolls, dates=dates,
        days=days, times=times, l=l,
        totalreg=total_registered(),
        datetoday2=today_disp(),
        mess="Attendance taken successfully!")


@app.route("/add", methods=["GET", "POST"])
def add():
    newusername = request.form.get("newusername", "").strip()
    newuserid   = request.form.get("newuserid", "").strip()

    if not newusername or not newuserid:
        names, rolls, dates, days, times, l = extract_attendance()
        return render_template("home.html",
            names=names, rolls=rolls, dates=dates,
            days=days, times=times, l=l,
            totalreg=total_registered(),
            datetoday2=today_disp(),
            mess="Username and User ID are required.")

    user_folder = f"static/faces/{newusername}_{newuserid}"
    os.makedirs(user_folder, exist_ok=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        names, rolls, dates, days, times, l = extract_attendance()
        return render_template("home.html",
            names=names, rolls=rolls, dates=dates,
            days=days, times=times, l=l,
            totalreg=total_registered(),
            datetoday2=today_disp(),
            mess="Could not open webcam. Check camera connection.")

    captured, frame_count = 0, 0
    while captured < NIMGS:
        ret, frame = cap.read()
        if not ret:
            break
        faces = extract_faces(frame)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 120, 255), 2)
            if frame_count % 5 == 0 and captured < NIMGS:
                img_path = f"{user_folder}/{newusername}_{captured}.jpg"
                cv2.imwrite(img_path, frame[y:y+h, x:x+w])
                captured += 1
        cv2.putText(frame, f"Capturing: {captured}/{NIMGS} | Press ESC to cancel",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 255), 2)
        cv2.imshow(f"Registering: {newusername}", frame)
        frame_count += 1
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured < NIMGS:
        delete_folder(user_folder)
        names, rolls, dates, days, times, l = extract_attendance()
        return render_template("home.html",
            names=names, rolls=rolls, dates=dates,
            days=days, times=times, l=l,
            totalreg=total_registered(),
            datetoday2=today_disp(),
            mess=f"Registration cancelled. Only {captured} images captured.")

    print(f"[INFO] Training model for {newusername}...")
    train_model()
    print("[INFO] Model trained successfully.")
    names, rolls, dates, days, times, l = extract_attendance()
    return render_template("home.html",
        names=names, rolls=rolls, dates=dates,
        days=days, times=times, l=l,
        totalreg=total_registered(),
        datetoday2=today_disp(),
        mess=f"User {newusername} registered successfully!")


@app.route("/attendance_data")
def attendance_data():
    names, rolls, dates, days, times, l = extract_attendance()
    records = [{"name": n, "roll": r, "date": d, "day": dy, "time": t}
               for n, r, d, dy, t in zip(names, rolls, dates, days, times)]
    return jsonify({"records": records, "count": l, "date": today_disp()})


@app.route("/export_csv")
def export_csv():
    csv_path = f"Attendance/Attendance-{today_str()}.csv"
    return send_file(csv_path, mimetype="text/csv",
        as_attachment=True,
        download_name=f"Attendance_{today_disp()}.csv")


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Face Recognition Attendance System")
    print("  Running at: http://127.0.0.1:5000")
    print("="*55 + "\n")
    app.run(debug=True, use_reloader=False)