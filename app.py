from flask import Flask, render_template, jsonify, request
from flask_sqlalchemy import SQLAlchemy
from datetime import date

app = Flask(__name__)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///attendance.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

class Attendance(db.Model):
    id     = db.Column(db.Integer, primary_key=True)
    name   = db.Column(db.String(100))
    date   = db.Column(db.String(20))
    status = db.Column(db.String(20), default="Present")

with app.app_context():
    db.create_all()
    if Attendance.query.count() == 0:
        for n in ["Tharun Tej","Ravi Kumar","Priya Sharma","Arjun Reddy"]:
            db.session.add(Attendance(name=n, date=str(date.today()), status="Present"))
        db.session.commit()

@app.route("/")
def index():
    records = Attendance.query.order_by(Attendance.id.desc()).all()
    return render_template("index.html", records=records, today=str(date.today()))

@app.route("/api/attendance")
def get_all():
    return jsonify([{"id":r.id,"name":r.name,"date":r.date,"status":r.status} for r in Attendance.query.all()])

@app.route("/api/mark", methods=["POST"])
def mark():
    d = request.json
    existing = Attendance.query.filter_by(name=d["name"], date=str(date.today())).first()
    if existing:
        return jsonify({"message": f"{d['name']} already marked ✓"})
    db.session.add(Attendance(name=d["name"], date=str(date.today())))
    db.session.commit()
    return jsonify({"message": f"✅ Marked for {d['name']}"})

@app.route("/api/attendance/<int:id>", methods=["DELETE"])
def delete(id):
    r = Attendance.query.get_or_404(id)
    db.session.delete(r)
    db.session.commit()
    return jsonify({"message": "Deleted"})

@app.route("/api/stats")
def stats():
    return jsonify({"total": Attendance.query.count(), "today": Attendance.query.filter_by(date=str(date.today())).count()})

if __name__ == "__main__":
    app.run(debug=True)