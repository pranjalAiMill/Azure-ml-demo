from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import pickle
import numpy as np

app = FastAPI()

# Load ML model at startup
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/predict")
def predict(x: float):
    prediction = model.predict(np.array([[x]]))
    return {"input": x, "prediction": float(prediction[0])}

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
        <body>
            <h2>Azure ML Demo</h2>
            <input id="num" type="number" />
            <button onclick="predict()">Predict</button>
            <p id="result"></p>

            <script>
                async function predict() {
                    let x = document.getElementById("num").value;
                    let res = await fetch(`/predict?x=${x}`);
                    let data = await res.json();
                    document.getElementById("result").innerText =
                        "Prediction: " + data.prediction;
                }
            </script>
        </body>
    </html>
    """

@app.get("/health")
def health():
    return {"status": "ok"}
