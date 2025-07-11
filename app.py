import os
import cv2
import numpy as np
from flask import Flask, render_template, request, send_file
from fpdf import FPDF
from io import BytesIO

app = Flask(__name__)

# Set the path to your fingerprint dataset
DATASET_PATH = 'fingerprints'  # structure: fingerprints/A+/img1.bmp etc.

def match_fingerprint(uploaded_img_path):
    sift = cv2.SIFT_create()
    bf = cv2.BFMatcher()

    uploaded_img = cv2.imread(uploaded_img_path, cv2.IMREAD_GRAYSCALE)
    if uploaded_img is None:
        return None

    kp1, des1 = sift.detectAndCompute(uploaded_img, None)
    best_match = {'group': None, 'matches': 0}

    for group_folder in os.listdir(DATASET_PATH):
        group_path = os.path.join(DATASET_PATH, group_folder)
        if not os.path.isdir(group_path):
            continue

        for img_file in os.listdir(group_path):
            if not img_file.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
                continue

            db_img_path = os.path.join(group_path, img_file)
            db_img = cv2.imread(db_img_path, cv2.IMREAD_GRAYSCALE)
            if db_img is None:
                continue

            kp2, des2 = sift.detectAndCompute(db_img, None)
            if des1 is None or des2 is None:
                continue

            matches = bf.knnMatch(des1, des2, k=2)
            good = [m for m, n in matches if m.distance < 0.75 * n.distance]

            if len(good) > best_match['matches']:
                best_match['matches'] = len(good)
                best_match['group'] = group_folder

    # Adjust threshold to improve precision/recall balance
    if best_match['matches'] > 20:
        return best_match['group']
    return None

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        name = request.form['name']
        age = request.form['age']
        email = request.form['email']
        phone = request.form['phone']
        file = request.files['fingerprint']

        if not file:
            return render_template('index.html', error='No file uploaded')

        filepath = os.path.join('uploads', file.filename)
        file.save(filepath)

        result = match_fingerprint(filepath)

        if result:
            return render_template('index.html', result=result, name=name, age=age, email=email, phone=phone)
        else:
            return render_template('index.html', error='Fingerprint not recognized', name=name, age=age, email=email, phone=phone)

    return render_template('index.html')

@app.route('/download', methods=['POST'])
def download_report():
    name = request.form['name']
    age = request.form['age']
    email = request.form['email']
    phone = request.form['phone']
    result = request.form['result']

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=14)
    pdf.cell(200, 10, txt="Blood Group Detection Report", ln=True, align='C')
    pdf.ln(10)

    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Blood Group: {result}", ln=True)
    pdf.cell(200, 10, txt=f"Name: {name}", ln=True)
    pdf.cell(200, 10, txt=f"Age: {age}", ln=True)
    pdf.cell(200, 10, txt=f"Email: {email}", ln=True)
    pdf.cell(200, 10, txt=f"Phone: {phone}", ln=True)

    buffer = BytesIO()
    pdf.output(buffer)
    buffer.seek(0)

    return send_file(buffer, as_attachment=True, download_name="blood_group_report.pdf", mimetype='application/pdf')

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True)
