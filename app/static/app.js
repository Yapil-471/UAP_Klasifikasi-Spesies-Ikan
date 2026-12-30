const $ = (id) => document.getElementById(id);
const form = $("form"), fileInput = $("file"), drop = $("drop"), results = $("results");

const NAMES = {
  "black sea sprat": "Sprat Laut Hitam", "gilt-head bream": "Ikan Kakap Kepala Emas (Gilt-Head Bream)",
  "hourse mackerel": "Ikan Selar (Horse Mackerel)", "horse mackerel": "Ikan Selar (Horse Mackerel)",
  "red mullet": "Ikan Biji Nangka Merah (Red Mullet)", "red sea bream": "Kakap Merah (Red Sea Bream)",
  "sea bass": "Kakap Laut (Sea Bass)", "shrimp": "Udang",
  "striped red mullet": "Biji Nangka Bergaris (Striped Red Mullet)", "trout": "Ikan Trout",
};
const displayName = (label) => NAMES[label.toLowerCase()] || label;

function el(tag, attrs = {}, ...children) {
  const node = Object.assign(document.createElement(tag), attrs);
  node.append(...children);
  return node;
}

function showThumb() {
  const file = fileInput.files[0];
  if (!file) return;
  $("thumb").src = URL.createObjectURL(file);
  $("thumb").hidden = false;
  $("droptext").hidden = true;
  results.replaceChildren();
  $("status").textContent = "";
}
fileInput.addEventListener("change", showThumb);
["dragover", "dragenter"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { fileInput.files = e.dataTransfer.files; showThumb(); });

const setOpacity = () => document.documentElement.style.setProperty("--heat", $("opacity").value / 100);
$("opacity").addEventListener("input", setOpacity);
setOpacity();

function card(image, result) {
  const heat = el("img", { className: "heat", src: result.top[0].heatmap, alt: "Heatmap Grad-CAM" });
  const buttons = result.top.map((p, i) => {
    const bar = el("i");
    bar.style.width = `${p.prob * 100}%`;
    const button = el("button", { type: "button", className: "pred", ariaPressed: String(i === 0) },
      el("span", {}, el("b", { textContent: displayName(p.label) }), el("em", { textContent: `${(p.prob * 100).toFixed(1)}%` })),
      el("span", { className: "bar" }, bar));
    button.addEventListener("click", () => {
      heat.src = p.heatmap;
      buttons.forEach((b) => (b.ariaPressed = String(b === button)));
    });
    return button;
  });
  return el("article", { className: "card" },
    el("h3", {}, result.model, el("small", { textContent: `${result.time_ms} ms` })),
    el("div", { className: "viewer" }, el("img", { src: image, alt: "Gambar yang diunggah" }), heat),
    ...buttons,
    el("p", { className: "hint", textContent: "Klik sebuah kelas untuk melihat Grad-CAM kelas tersebut." }));
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files[0]) { $("status").textContent = "Pilih sebuah gambar terlebih dahulu."; return; }
  $("submit").disabled = true;
  $("submit").classList.add("loading");
  form.setAttribute("aria-busy", "true");
  $("status").textContent = "Sedang menganalisis...";
  results.replaceChildren();
  try {
    const response = await fetch("/api/predict", { method: "POST", body: new FormData(form) });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    results.replaceChildren(...data.results.map((r) => card(data.image, r)));
    const labels = new Set(data.results.map((r) => r.top[0].label));
    $("status").textContent = data.results.length < 2 ? "" :
      labels.size === 1 ? "Kedua model sepakat." : "Kedua model memberi jawaban berbeda.";
  } catch (error) {
    $("status").textContent = error.message || "Server tidak dapat dihubungi. Coba lagi.";
  } finally {
    $("submit").disabled = false;
    $("submit").classList.remove("loading");
    form.removeAttribute("aria-busy");
  }
});
