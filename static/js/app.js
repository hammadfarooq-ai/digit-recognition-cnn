(function () {
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const resultDigit = document.getElementById("result-digit");
  const resultConfidence = document.getElementById("result-confidence");
  const resultBar = document.getElementById("result-bar");
  const healthEl = document.getElementById("health");
  const historyEl = document.getElementById("history");

  const CANVAS_SIZE = 280;
  let isDrawing = false;
  let lastX = 0;
  let lastY = 0;

  // Canvas: white on black (MNIST-like)
  function initCanvas() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 14;
    ctx.lineCap = "round";
  }

  function getMousePos(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  canvas.addEventListener("mousedown", function (e) {
    isDrawing = true;
    const p = getMousePos(e);
    lastX = p.x;
    lastY = p.y;
  });

  canvas.addEventListener("mousemove", function (e) {
    if (!isDrawing) return;
    const p = getMousePos(e);
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
    lastX = p.x;
    lastY = p.y;
  });

  canvas.addEventListener("mouseup", () => (isDrawing = false));
  canvas.addEventListener("mouseleave", () => (isDrawing = false));

  document.getElementById("btn-clear").addEventListener("click", function () {
    initCanvas();
    resultDigit.textContent = "—";
    resultConfidence.textContent = "";
    resultBar.innerHTML = "";
  });

  function setResult(digit, confidence, probabilities) {
    resultDigit.textContent = digit;
    resultConfidence.textContent = "Confidence: " + (confidence * 100).toFixed(2) + "%";
    resultBar.innerHTML = '<div class="fill" style="width:' + (confidence * 100) + '%"></div>';
  }

  function setError(msg) {
    resultDigit.textContent = "?";
    resultConfidence.textContent = msg;
    resultBar.innerHTML = "";
  }

  function getCanvasDataUrl() {
    return canvas.toDataURL("image/png");
  }

  function predictFromDataUrl(dataUrl) {
    return fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: dataUrl }),
    }).then(function (res) {
      return res.json().then(function (data) {
        if (!res.ok) throw new Error(data.error || "Prediction failed");
        return data;
      });
    });
  }

  document.getElementById("btn-predict-canvas").addEventListener("click", function () {
    const dataUrl = getCanvasDataUrl();
    predictFromDataUrl(dataUrl)
      .then(function (data) {
        setResult(data.digit, data.confidence, data.probabilities);
        loadRecent();
      })
      .catch(function (err) {
        setError(err.message);
      });
  });

  document.getElementById("btn-upload").addEventListener("click", function () {
    const input = document.getElementById("file-input");
    input.click();
  });

  document.getElementById("file-input").addEventListener("change", function () {
    const file = this.files && this.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = function () {
      const dataUrl = reader.result;
      predictFromDataUrl(dataUrl)
        .then(function (data) {
          setResult(data.digit, data.confidence, data.probabilities);
          loadRecent();
        })
        .catch(function (err) {
          setError(err.message);
        });
    };
    reader.readAsDataURL(file);
  });

  function checkHealth() {
    fetch("/api/health")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        healthEl.textContent = data.model_loaded ? "Model ready" : data.message;
        healthEl.className = "health " + (data.model_loaded ? "ready" : "not-ready");
      })
      .catch(function () {
        healthEl.textContent = "Server unreachable";
        healthEl.className = "health not-ready";
      });
  }

  function loadRecent() {
    fetch("/api/recent?limit=20")
      .then(function (res) { return res.json(); })
      .then(function (data) {
        const rows = data.predictions || [];
        if (rows.length === 0) {
          historyEl.innerHTML = '<div class="empty">No predictions yet.</div>';
          return;
        }
        let html = "<table><thead><tr><th>Time</th><th>Source</th><th>Digit</th><th>Confidence</th></tr></thead><tbody>";
        rows.forEach(function (r) {
          const time = r.timestamp ? r.timestamp.replace("T", " ").slice(0, 19) : "";
          html += "<tr><td>" + time + "</td><td>" + (r.source || "") + "</td><td class=\"digit\">" + (r.predicted_digit ?? "") + "</td><td>" + (r.confidence != null ? (r.confidence * 100).toFixed(1) + "%" : "") + "</td></tr>";
        });
        html += "</tbody></table>";
        historyEl.innerHTML = html;
      })
      .catch(function () {
        historyEl.innerHTML = '<div class="empty">Could not load history.</div>';
      });
  }

  initCanvas();
  checkHealth();
  loadRecent();
})();
