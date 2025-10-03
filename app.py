from flask import Flask, render_template, request
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Function for applying filters
def process_image(image_path, operation):
    img = cv2.imread(image_path)

    if operation == "GaussianBlur":
        processed = cv2.GaussianBlur(img, (15, 15), 0)

    elif operation == "MedianBlur":
        processed = cv2.medianBlur(img, 5)

    elif operation == "BilateralFilter":
        processed = cv2.bilateralFilter(img, 9, 75, 75)

    elif operation == "Sharpening":
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        processed = cv2.filter2D(img, -1, kernel)

    elif operation == "CannyEdgeDetection":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed = cv2.Canny(gray, 100, 200)

    elif operation == "ThresholdImage":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, processed = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    elif operation == "Bitwise_OP":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        processed = cv2.bitwise_and(img, img, mask=mask)

    elif operation == "Sobel":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        processed = cv2.magnitude(sobelx, sobely).astype(np.uint8)

    elif operation == "Laplacian":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed = cv2.Laplacian(gray, cv2.CV_64F).astype(np.uint8)

    elif operation == "Erosion":
        kernel = np.ones((5,5), np.uint8)
        processed = cv2.erode(img, kernel, iterations=1)

    elif operation == "Dilation":
        kernel = np.ones((5,5), np.uint8)
        processed = cv2.dilate(img, kernel, iterations=1)

    elif operation == "MorphGradient":
        kernel = np.ones((5,5), np.uint8)
        processed = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)

    elif operation == "Invert":
        processed = cv2.bitwise_not(img)

    elif operation == "Sepia":
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        processed = cv2.transform(img, kernel)
        processed = np.clip(processed, 0, 255)

    elif operation == "GrayScale":
        processed = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ---------- NEW FILTERS ----------
    elif operation == "Cartoon":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 250, 250)
        processed = cv2.bitwise_and(color, color, mask=edges)

    elif operation == "PencilSketchGray":
        gray, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        processed = sketch

    elif operation == "PencilSketchColor":
        gray, sketch = cv2.pencilSketch(img, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        processed = gray

    elif operation == "Emboss":
        kernel = np.array([[ -2, -1, 0],
                           [ -1, 1, 1],
                           [ 0, 1, 2]])
        processed = cv2.filter2D(img, -1, kernel)

    elif operation == "HSV":
        processed = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    elif operation == "CLAHE":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        processed = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    elif operation == "BrightnessContrast":
        alpha = 1.5  # Contrast
        beta = 50    # Brightness
        processed = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    else:
        processed = img

    output_path = os.path.join(app.config["UPLOAD_FOLDER"], "processed.jpg")
    cv2.imwrite(output_path, processed)
    return output_path


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        operation = request.form.get("operation")

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            process_image(filepath, operation)
            return render_template("index.html", uploaded_image=filename, processed_image="processed.jpg")

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
