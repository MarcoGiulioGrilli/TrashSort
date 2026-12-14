const $ = (id) => document.getElementById(id);
const CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
let current = null; // { file, prediction }

async function loadMunicipalities() {
  const r = await fetch("/api/municipalities");
  const d = await r.json();
  const sel = $("municipality");
  d.municipalities.forEach((m) => { const o = document.createElement("option"); o.value = o.textContent = m; sel.appendChild(o); });
  sel.value = d.default;
  sel.addEventListener("change", () => { if (current) classify(current.file); });
}

function showError(msg) { $("error").textContent = msg; $("error").hidden = !msg; }

function setPreview(file) {
  const url = URL.createObjectURL(file);
  $("preview").src = url; $("preview").hidden = false; $("placeholder").hidden = true;
}

async function classify(file) {
  showError(""); $("result").hidden = true; $("loading").hidden = false;
  const fd = new FormData();
  fd.append("image", file);
  fd.append("municipality", $("municipality").value);
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "Something went wrong.");
    current = { file, prediction: d };
    render(d);
  } catch (e) {
    showError(e.message || "The service is not reachable. Please try again.");
  } finally {
    $("loading").hidden = true;
  }
}

function render(d) {
  $("sure").hidden = d.unsure;
  $("unsure").hidden = !d.unsure;
  if (!d.unsure) {
    $("bin").style.background = d.container.color;
    $("binName").textContent = d.container.container;
    $("material").textContent = cap(d.predicted_class);
    $("confText").textContent = Math.round(d.confidence * 100) + "%";
    $("confBar").style.width = Math.round(d.confidence * 100) + "%";
    $("explain").textContent = d.container.explanation;
  } else {
    $("thr").textContent = Math.round(d.threshold * 100) + "%";
    $("alts").innerHTML = "";
    d.alternatives.forEach((a) => {
      const el = document.createElement("div");
      el.className = "alt";
      el.innerHTML = `<div class="swatch" style="background:${a.container.color}"></div>
        <div><strong>${cap(a.class)}</strong> · ${Math.round(a.probability * 100)}%<br>
        <span class="muted">${a.container.container}</span></div>`;
      $("alts").appendChild(el);
    });
  }
  $("probs").innerHTML = Object.entries(d.probabilities).sort((a, b) => b[1] - a[1]).map(([c, p]) =>
    `<div class="prob"><span>${cap(c)}</span><div class="pbar"><div style="width:${(p * 100).toFixed(1)}%"></div></div><span>${(p * 100).toFixed(1)}%</span></div>`).join("");
  $("meta").textContent = `Model v${d.model_version} · inference ${d.inference_ms} ms · ${d.municipality}`;
  $("correct").hidden = true; $("thanks").hidden = true; $("consent").checked = false;
  $("yes").disabled = $("no").disabled = false;
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function sendFeedback(correctClass) {
  const fd = new FormData();
  fd.append("prediction_id", current.prediction.prediction_id);
  fd.append("correct_class", correctClass);
  const consent = $("consent").checked;
  fd.append("consent", consent);
  if (consent) fd.append("image", current.file);
  const r = await fetch("/api/feedback", { method: "POST", body: fd });
  if (r.ok) { $("thanks").hidden = false; $("correct").hidden = true; $("yes").disabled = $("no").disabled = true; }
  else showError("Your answer could not be saved.");
}

async function loadSamples() {
  const r = await fetch("/api/samples");
  const d = await r.json();
  if (!d.samples.length) return;
  d.samples.forEach((url) => {
    const b = document.createElement("button");
    b.className = "sample"; b.title = "Try this photo";
    b.innerHTML = `<img src="${url}" alt="Test photo">`;
    b.addEventListener("click", async () => {
      const blob = await (await fetch(url)).blob();
      const f = new File([blob], url.split("/").pop(), { type: "image/jpeg" });
      setPreview(f); classify(f);
    });
    $("samples").appendChild(b);
  });
  $("samplesBox").hidden = false;
}

function init() {
  loadMunicipalities().catch(() => showError("The service is not reachable."));
  loadSamples().catch(() => {});
  $("pick").addEventListener("click", () => $("file").click());
  $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) { setPreview(f); classify(f); } e.target.value = ""; });
  const drop = $("drop");
  ["dragover", "dragenter"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) { setPreview(f); classify(f); } });
  $("yes").addEventListener("click", () => sendFeedback(current.prediction.predicted_class));
  $("no").addEventListener("click", () => {
    $("chips").innerHTML = "";
    CLASSES.forEach((c) => {
      const b = document.createElement("button"); b.className = "chip"; b.textContent = cap(c);
      b.addEventListener("click", () => sendFeedback(c)); $("chips").appendChild(b);
    });
    $("correct").hidden = false;
  });
}
init();
