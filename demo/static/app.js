const $ = id => document.getElementById(id);
const view = $("view"), pen = view.getContext("2d");
let photo = null;      // the picture in the lens
let original = null;   // the file, sent as it is when the person did not zoom or move
let truth = null;      // the real answer, only for examples
let zoom = 1, x = 0.5, y = 0.5;   // the middle of the lens, from 0 to 1
let last = null;

// ---------- The lens ----------
$("ticks").innerHTML = Array.from({length: 72}, (_, i) =>
  `<line x1="200" x2="200" y1="${i % 6 ? 17 : 9}" y2="29" stroke="#f4b09c" stroke-width="${i % 6 ? 1.5 : 3}" transform="rotate(${i * 5} 200 200)"/>`).join("");

function area() {
  const side = Math.min(photo.width, photo.height) / zoom;
  const left = Math.min(Math.max(x * photo.width - side / 2, 0), photo.width - side);
  const top = Math.min(Math.max(y * photo.height - side / 2, 0), photo.height - side);
  x = (left + side / 2) / photo.width;
  y = (top + side / 2) / photo.height;
  return [left, top, side, side];
}
function draw() {
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, view.width, view.height);
  pen.drawImage(photo, ...area(), 0, 0, view.width, view.height);
}
function showPart(name) {
  for (const part of ["start", "working", "result"]) $(part).hidden = part !== name;
}
function showError(text) {
  showPart("start");
  $("error").textContent = text;
  $("error").hidden = false;
}
function changed() {   // the old answer does not belong to the new view
  $("why").hidden = true;
  $("error").hidden = true;
  showPart("start");
  $("check").disabled = !photo;
}
async function openPhoto(file, answer = null) {
  try {
    const picture = await createImageBitmap(file);
    if (picture.width < 64 || picture.height < 64) return showError("This photo is too small. Use one that is at least 64 pixels wide and high.");
    photo = picture;
  } catch {
    return showError("This file could not be opened as a photo. Try a JPG or PNG.");
  }
  original = file; truth = answer; zoom = 1; x = y = 0.5;
  $("zoom").value = 1;
  view.hidden = $("zoomRow").hidden = false;
  $("drop").hidden = true;
  changed();
  draw();
}

$("file").onchange = e => { if (e.target.files[0]) openPhoto(e.target.files[0]); e.target.value = ""; };
$("change").onclick = $("again").onclick = () => $("file").click();
$("zoom").oninput = e => { zoom = +e.target.value; changed(); draw(); };
let grab = null;
view.onpointerdown = e => { grab = [e.clientX, e.clientY]; view.setPointerCapture(e.pointerId); };
view.onpointermove = e => {
  if (!grab || !photo) return;
  const dx = e.clientX - grab[0], dy = e.clientY - grab[1];
  if (!dx && !dy) return;
  const side = Math.min(photo.width, photo.height) / zoom, scale = side / view.clientWidth;
  x -= dx * scale / photo.width;
  y -= dy * scale / photo.height;
  grab = [e.clientX, e.clientY];
  changed();
  draw();
};
view.onpointerup = view.onpointercancel = () => { grab = null; };
document.ondragover = e => { e.preventDefault(); $("ring").classList.add("over"); };
document.ondragleave = e => { if (!e.relatedTarget) $("ring").classList.remove("over"); };
document.ondrop = e => {
  e.preventDefault();
  $("ring").classList.remove("over");
  if (e.dataTransfer.files[0]) openPhoto(e.dataTransfer.files[0]);
  else showError("Only the link was dropped. Copy the image itself and paste it with Ctrl+V.");
};
document.onpaste = e => {
  const file = [...e.clipboardData.files].find(f => f.type.startsWith("image/"));
  if (file) openPhoto(file); else showError("There is no photo in the clipboard. Right-click a photo, choose Copy image, then paste.");
};
for (const button of document.querySelectorAll(".example")) button.onclick = async () => {
  const answer = await fetch("/example/" + button.dataset.number);
  await openPhoto(await answer.blob(), button.dataset.truth);
  check();
};

// ---------- The answer ----------
async function photoToSend() {
  if (zoom === 1 && Math.abs(x - 0.5) < 0.001 && Math.abs(y - 0.5) < 0.001) return original;
  const [left, top, side] = area(), small = document.createElement("canvas");
  small.width = small.height = Math.min(Math.round(side), 1500);
  small.getContext("2d").drawImage(photo, left, top, side, side, 0, 0, small.width, small.height);
  return new Promise(done => small.toBlob(done, "image/png"));
}
async function check() {
  showPart("working");
  const sent = photo, form = new FormData();
  try {
    form.append("photo", await photoToSend(), "photo");
    const answer = await fetch("/predict", {method: "POST", body: form});
    const data = await answer.json();
    if (photo !== sent) return;   // another photo was opened while we waited
    if (!answer.ok) return showError(data.error);
    last = data;
    showResult(data);
  } catch {
    showError("The demo did not answer. Check that the black window is still open, then try again.");
  }
}
$("check").onclick = check;

function scale(box, value) {
  box.innerHTML = '<div class="bar"><div class="pin"></div></div><div class="ends"><span>Benign</span><span>Malignant</span></div>';
  box.querySelector(".pin").style.left = 3 + value * 94 + "%";
}
const percent = v => v > 0.995 ? "over 99%" : v < 0.005 ? "under 1%" : Math.round(v * 100) + "%";

function showResult(data) {
  showPart("result");
  const malignant = data.answer === "malignant", score = malignant ? data.e2_malignant : 1 - data.e2_malignant;
  $("verdict").textContent = malignant ? "Malignant" : "Benign";
  $("verdict").className = data.answer;
  scale($("scale2"), data.e2_malignant);
  $("meaning").textContent = `The model's own score for "${data.answer}" is ${percent(score)}. ` + (malignant
    ? "This is not a diagnosis. The model also gives false alarms."
    : "This does not mean the lesion is safe. At new hospitals the model missed about half of the cancers.");
  $("truth").hidden = !truth;
  if (truth) $("truth").textContent = `Real answer: ${truth}. ` + (truth === data.answer ? "The model is right."
    : score > 0.95 ? "The model is wrong here, and very sure about it." : "The model is wrong here.");

  const odd = data.photo_check === "not_lesion";
  $("notice").hidden = data.photo_check === "usual";
  $("notice").querySelector("b").textContent = odd ? "This may not be a skin lesion photo" : "This photo is unusual for the model";
  $("notice").querySelector("p").textContent = odd
    ? "It looks less like our training photos than any of our 2,138 validation photos did, so the answer would mean very little."
    : "It looks different from most photos the model learned from. Trust this answer less.";
  $("anyway").hidden = !odd;
  $("answer").hidden = odd;
  $("why").hidden = odd;
  explain(data);
}
$("anyway").onclick = () => { $("answer").hidden = $("why").hidden = false; $("anyway").hidden = true; };

function explain(data) {
  $("seen").src = data.photo;
  scale($("scale1"), data.e1_malignant);
  $("agree").textContent = data.e1_answer === data.answer
    ? `It agrees: ${data.e1_answer}.` : `It disagrees: ${data.e1_answer}. When the two methods disagree, be extra careful.`;
  $("sentences").replaceChildren(...data.sentences.map(s => Object.assign(document.createElement("li"), {textContent: s.text})));

  const picture = new Image();
  picture.onload = () => {
    // Make the 7 x 7 map smooth, then darken the parts that did not matter
    const grid = document.createElement("canvas"), g = grid.getContext("2d");
    grid.width = grid.height = 7;
    const dots = g.createImageData(7, 7);
    data.map.forEach((value, i) => { dots.data.set([43, 16, 32, 215 * (1 - value)], i * 4); });
    g.putImageData(dots, 0, 0);
    const c = $("map").getContext("2d"), size = $("map").width;
    c.clearRect(0, 0, size, size);
    c.drawImage(picture, 0, 0, size, size);
    c.imageSmoothingQuality = "high";
    c.drawImage(grid, 0, 0, size, size);
    fillPatches(data.photo);
  };
  picture.src = data.photo;
  drawBars(data.features);
  $("barsText").textContent = "The photo is now a short list of numbers. This is the pattern of the photo you checked.";
}

// ---------- How it works ----------
function fillPatches(source) {
  $("patches").innerHTML = '<div class="grid">' + Array.from({length: 196}, (_, i) =>
    `<i style="background-position:${(i % 14) / 13 * 100}% ${Math.floor(i / 14) / 13 * 100}%"></i>`).join("") + "</div>";
  if (source) for (const i of $("patches").querySelectorAll("i")) i.style.backgroundImage = `url(${source})`;
}
function drawBars(numbers) {   // 512 numbers as 16 rows of 32 small squares
  const c = $("bars").getContext("2d");
  $("bars").height = 128;
  numbers.forEach((n, i) => {
    const strength = Math.min(Math.abs(n) / 0.09, 1);
    c.fillStyle = n < 0 ? `rgba(31,63,208,${strength})` : `rgba(142,18,56,${strength})`;
    c.fillRect(i % 32 * 8, Math.floor(i / 32) * 8, 7, 7);
  });
}
const firstExample = document.querySelector(".example img");
fillPatches(firstExample && firstExample.getAttribute("src"));
drawBars(Array(512).fill(0.02));
$("blocks").innerHTML = "<i></i>".repeat(12);

// ---------- Results and data ----------
const results = JSON.parse($("results-data").textContent);
function drawChart(score) {
  const key = score === "f1" ? "" : "_recall", low = score === "f1" ? 0.4 : 0.1;
  const place = v => (v - low) / (1 - low) * 100, text = v => score === "f1" ? v.toFixed(2) : Math.round(v * 100) + "%";
  const rows = [...results].sort((a, b) => b["external" + key] - a["external" + key]);
  $("chart").innerHTML = rows.map(r => {
    const a = r["external" + key], b = r["test" + key];
    return `<div class="line ${r.name.startsWith("DermLIP") ? "live" : ""}"><div>${r.name}</div><div class="track">
      <s style="left:${place(a)}%;width:${place(b) - place(a)}%"></s><i class="new" style="left:${place(a)}%"></i><i class="known" style="left:${place(b)}%;margin-left:-8px"></i>
      <span class="a" style="left:${place(a)}%">${text(a)}</span><span class="b" style="left:${place(b)}%">${text(b)}</span></div></div>`;
  }).join("");
}
for (const button of document.querySelectorAll("[data-score]")) button.onclick = () => {
  for (const b of document.querySelectorAll("[data-score]")) b.setAttribute("aria-pressed", b === button);
  drawChart(button.dataset.score);
};
drawChart("f1");

$("splits").innerHTML = [
  ["Training", "The model learns from these", 4997, 4977], ["Validation", "Used to choose the best version", 1071, 1067],
  ["Test", "New patients, known hospitals", 1071, 1067], ["External test", "Hospitals never seen before", 1955, 2828],
].map(([name, use, good, bad]) => `<div class="split ${good < 1500 ? "short" : ""}"><div><b>${name}: ${(good + bad).toLocaleString("en")}</b><small>${use}</small></div>
  <div class="amount"><div class="g" style="width:${good / 99.74}%">${good.toLocaleString("en")}<span class="word">&nbsp;benign</span></div><div class="m" style="width:${bad / 99.74}%">${bad.toLocaleString("en")}<span class="word">&nbsp;malignant</span></div></div></div>`).join("");
