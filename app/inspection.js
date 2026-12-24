"use strict";

const byId = (id) => document.getElementById(id);
const category = byId("category");
const sample = byId("sample");
const slider = byId("threshold");
const library = byId("products");
const preview = Boolean(window.preview);
let products;
let current;
let score;
let request = 0;
let upload;

function title(value) {
  return value[0].toUpperCase() + value.slice(1).replaceAll("_", " ");
}

function sampleName(id) {
  const [, , type, number] = id.split("/");
  return title(type) + " · " + number;
}

function showCount(id, hits, total) {
  const denominator = document.createElement("small");
  denominator.textContent = " / " + total;
  byId(id).replaceChildren(String(hits), denominator);
}

// Keep the plot and counts on the complete saved test split, even for an uploaded query.
function plotDistribution() {
  const bins = Array.from({ length: 40 }, () => [0, 0]);
  for (const [, value, label] of current.cases) {
    bins[Math.floor((bins.length * value) / slider.max)][label]++;
  }
  const peak = Math.max(...bins.map(([a, b]) => a + b));
  const bars = bins.map(([good, defect], index) => {
    const bar = document.createElement("i");
    const segment = document.createElement("b");
    const limit = (i) => ((i * slider.max) / bins.length).toFixed(2);
    bar.title =
      limit(index) + "–" + limit(index + 1) + " · " + good + " good · " + defect + " defects";
    bar.style.height = (100 * (good + defect)) / peak + "%";
    segment.style.height = (100 * defect) / (good + defect || 1) + "%";
    bar.append(segment);
    return bar;
  });
  byId("chart").replaceChildren(...bars);
  byId("group").textContent = current.cases.length + " images";
  byId("group").title = current.held ? "Held-out product" : "Development product";
  byId("calibrated").textContent = "Calibrated · " + current.threshold.toFixed(4);
  byId("max").textContent = Number(slider.max).toFixed(2);
  byId("calibration").style.left = (100 * current.threshold) / slider.max + "%";
}

function update() {
  const custom = byId("refs").files.length > 0;
  const threshold = Number(slider.value);
  byId("score").textContent = score == null ? "—" : score.toFixed(4);
  byId("standard").hidden = custom;
  byId("custom").hidden = !custom;
  byId("badge").hidden = byId("decision").hidden = custom || score == null;
  if (custom) return;
  const flag = score != null && score >= threshold;
  byId("badge").classList.toggle("flag", flag);
  byId("badge")
    .querySelector("use")
    .setAttribute("href", flag ? "#alert" : "#check");
  byId("decision").textContent = score == null ? "" : flag ? "Flag" : "Pass";
  byId("value").textContent = threshold.toFixed(4);
  byId("calibration").hidden = threshold === current.threshold;
  byId("standard").style.setProperty("--position", (100 * threshold) / slider.max + "%");
  for (const [label, id] of [
    [1, "caught"],
    [0, "alarms"],
  ]) {
    const cases = current.cases.filter((row) => row[2] === label);
    showCount(id, cases.filter((row) => row[1] >= threshold).length, cases.length);
  }
}

async function scoreLocally(file) {
  const refs = Array.from(byId("refs").files);
  if (refs.length && refs.length !== 4)
    throw Error("Choose exactly four normal references or use the standard bank.");
  const files = file ? [...refs, file] : refs;
  if (files.some((f) => !f.size || f.size > 8000000))
    throw Error("Choose a nonempty PNG or JPEG up to 8 MB.");
  const response = await fetch("/inspect", {
    method: "POST",
    headers: {
      "X-Inspection": "1",
      Category: category.value,
      Sample: sample.value,
      "Reference-Sizes": refs.map((f) => f.size).join(","),
    },
    body: new Blob(files),
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error);
  return result;
}

async function inspect() {
  const file = upload;
  const serial = ++request;
  const id = sample.value;
  const row = current.cases.find(([key]) => key === id);
  const status = byId("status");
  const custom = byId("refs").files.length > 0;
  byId("clear").hidden = !custom;
  byId("localNote").textContent = custom
    ? "Choose four distinct normal images, separate from the query."
    : "Local only · PNG or JPEG up to 8 MB";
  byId("truth").textContent = file
    ? "Unknown · " + file.name
    : row[2]
      ? "Defect · " + title(id.split("/")[2])
      : "Good part";

  score = null;
  update();
  byId("pictures").hidden = true;
  byId("enlarge").disabled = true;
  byId("stage").setAttribute("aria-busy", "true");
  status.textContent = preview
    ? "Loading example…"
    : "Scoring locally… Building a new reference bank can take a few minutes.";
  status.hidden = false;
  try {
    const result = preview ? current.examples[id] : await scoreLocally(file);
    // A newer product or file may have been selected while the CPU was busy.
    if (serial !== request) return;
    // Reveal both images together, even on a slow connection.
    await Promise.all(
      ["original", "overlay"].map((key) => {
        const image = byId(key);
        image.src = result[key];
        return image.decode();
      }),
    );
    if (serial !== request) return;
    score = preview ? row[1] : result.score;
    byId("pictures").hidden = false;
    byId("enlarge").disabled = false;
    status.hidden = true;
    update();
  } catch (error) {
    if (serial === request) status.textContent = error.message;
  } finally {
    if (serial === request) byId("stage").setAttribute("aria-busy", "false");
  }
}

function product(name, selected) {
  category.value = name;
  current = products[name];
  upload = null;
  byId("refs").value = "";
  sample.replaceChildren();
  const cases = preview ? Object.keys(current.examples) : current.cases.map(([id]) => id);
  for (const id of cases) sample.add(new Option(sampleName(id), id));
  // Open the strongest defect first, using the same example in both modes.
  const defects = current.cases.filter((row) => row[2]);
  sample.value = selected || defects.reduce((a, b) => (a[1] >= b[1] ? a : b))[0];
  slider.max = Math.max(current.threshold, ...current.cases.map((row) => row[1])) * 1.05;
  slider.value = current.threshold;
  plotDistribution();
  for (const button of library.children) {
    const active = button.value === name;
    button.setAttribute("aria-pressed", String(active));
    if (
      active &&
      (button.offsetLeft < library.scrollLeft ||
        button.offsetLeft + button.offsetWidth > library.scrollLeft + library.clientWidth)
    ) {
      library.scrollLeft = button.offsetLeft - (library.clientWidth - button.offsetWidth) / 2;
    }
  }
  inspect();
}

function selectTestImage() {
  if (upload) {
    upload = null;
    sample.options[0].remove();
  }
  inspect();
}

function move(step) {
  if (upload) {
    sample.selectedIndex = step > 0 ? 1 : sample.length - 1;
    selectTestImage();
    return;
  }
  const index = sample.selectedIndex;
  sample.selectedIndex = (index + step + sample.length) % sample.length;
  inspect();
}

function buildLibrary() {
  for (const name of Object.keys(products).sort()) {
    category.add(new Option(title(name), name));
    const button = document.createElement("button");
    const image = document.createElement("img");
    image.alt = "";
    image.onerror = () => (image.hidden = true);
    const source =
      products[name].thumbnail || (preview && Object.values(products[name].examples)[0].original);
    if (source) image.src = source;
    else image.hidden = true;
    button.append(image, title(name));
    button.value = name;
    button.onclick = () => {
      product(name);
      if (byId("stage").getBoundingClientRect().top < 0) {
        document.querySelector(".viewer").scrollIntoView({ block: "start" });
      }
    };
    library.append(button);
  }
  byId("count").textContent = category.length;
  const scroll = (direction) =>
    library.scrollBy({
      left: direction * library.clientWidth * 0.8,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "instant"
        : "smooth",
    });
  byId("left").onclick = () => scroll(-1);
  byId("right").onclick = () => scroll(1);
  function arrows() {
    byId("left").disabled = library.scrollLeft <= 1;
    byId("right").disabled = library.scrollLeft + library.clientWidth >= library.scrollWidth - 1;
  }
  library.onscroll = arrows;
  new ResizeObserver(arrows).observe(library);
  arrows();
}

function compare(split) {
  byId("pictures").classList.toggle("split", split);
  byId("pair").setAttribute("aria-pressed", String(!split));
  byId("wipe").setAttribute("aria-pressed", String(split));
  byId("divider").hidden = !split;
}
byId("pair").onclick = () => compare(false);
byId("wipe").onclick = () => compare(true);
byId("divider").oninput = (e) => byId("pictures").style.setProperty("--cut", e.target.value + "%");
byId("enlarge").onclick = () => {
  byId("zoom").append(byId("pictures"));
  byId("zoom").showModal();
};
byId("zoom").onclose = () => byId("stage").prepend(byId("pictures"));
byId("help").onclick = () => byId("guide").showModal();
slider.oninput = update;
byId("reset").onclick = () => {
  slider.value = current.threshold;
  update();
};
byId("miss").onclick = () => product("pill", "pill/test/crack/001");
byId("falseAlarm").onclick = () => product("carpet", "carpet/test/good/006");
category.onchange = () => product(category.value);
sample.onchange = selectTestImage;
byId("previous").onclick = () => move(-1);
byId("following").onclick = () => move(1);
byId("uploadQuery").onclick = () => byId("file").click();
byId("file").onchange = (e) => {
  if (!e.target.files.length) return;
  if (!upload) {
    const option = new Option("Uploaded image", "");
    option.disabled = true;
    sample.add(option, 0);
  }
  upload = e.target.files[0];
  sample.selectedIndex = 0;
  inspect();
  e.target.value = "";
};
byId("uploadRefs").onclick = () => byId("refs").click();
byId("refs").onchange = () => {
  inspect();
};
byId("clear").onclick = () => {
  byId("refs").value = "";
  inspect();
};

function panel(benchmarks) {
  byId("benchmarks").hidden = !benchmarks;
  byId("inspection").hidden = benchmarks;
  byId("benchTab").setAttribute("aria-pressed", String(benchmarks));
  byId("inspectTab").setAttribute("aria-pressed", String(!benchmarks));
}
byId("benchTab").onclick = () => panel(true);
byId("inspectTab").onclick = () => panel(false);

const names = {
  wrn50: "WideResNet-50",
  vit_sup: "Supervised ViT-B",
  clip: "CLIP ViT-B",
  dinov2: "DINOv2 ViT-B",
};
function rankingRow(name, score, spread = "") {
  const entry = document.createElement("div");
  const label = document.createElement("strong");
  const track = document.createElement("i");
  const bar = document.createElement("b");
  const value = document.createElement("span");
  label.textContent = name;
  bar.style.width = Number(score) * 100 + "%";
  track.setAttribute("aria-hidden", "true");
  track.append(bar);
  value.textContent = Number(score).toFixed(3) + spread;
  entry.append(label, track, value);
  return entry;
}

function buildBenchmarks(rows) {
  const shots = byId("shots");
  function rank(k) {
    const full = k === "all";
    const field = full ? "full" : "mean";
    const selected = rows.filter((row) => row.k === (full ? "0" : k));
    selected.sort((a, b) => b[field] - a[field]);
    byId("ranking").replaceChildren(
      ...selected.map((row) => {
        const spread = full || k === "0" ? "" : " ± " + Number(row.std).toFixed(3);
        return rankingRow(names[row.backbone], row[field], spread);
      }),
    );
    for (const button of shots.children)
      button.setAttribute("aria-pressed", String(button.value === k));
    byId("method").textContent = full
      ? "Mean image AUROC with each product’s normal training set, reserving 10% for calibration and retaining a 10% coreset of patches."
      : k === "0"
        ? "Mean image AUROC with a shared bank built from ten other products. No images of the target product enter the reference bank."
        : "Mean image AUROC across five held-out products, with ± one sample standard deviation across five draws. Each bank uses every patch from the selected normal images.";
  }
  for (const k of ["0", "1", "2", "4", "8", "all"]) {
    const button = document.createElement("button");
    button.textContent = k === "all" ? "Full bank" : k;
    button.value = k;
    button.onclick = () => rank(k);
    shots.append(button);
  }
  rank("8");
}

function setupStudies() {
  const studies = ["product", "shift", "zero"];
  for (const name of studies) {
    byId(name + "Study").onclick = () => {
      for (const id of studies) {
        byId(id + "Panel").hidden = id !== name;
        byId(id + "Study").setAttribute("aria-pressed", String(id === name));
      }
      byId("studyModel").textContent = name === "zero" ? "CLIP & PatchCore" : "PatchCore";
      byId("studyScope").textContent =
        name === "shift" ? "All 15 products" : "Five held-out products";
    };
  }
}

function buildZeroShot(rows) {
  const select = byId("zeroProduct");
  const methods = [
    ["CLIP text", "text"],
    ["CLIP bank", "clip_bank"],
    ["WideResNet bank", "wrn50_bank"],
  ];
  for (const { category } of rows) {
    select.add(new Option(category === "mean" ? "All five products" : title(category), category));
  }
  select.value = "mean";
  function render() {
    const row = rows.find((r) => r.category === select.value);
    const mean = row.category === "mean";
    const ranked = [...methods].sort((a, b) => Number(row[b[1]]) - Number(row[a[1]]));
    byId("zeroRanking").replaceChildren(...ranked.map(([name, key]) => rankingRow(name, row[key])));
    byId("zeroCount").textContent = row.n_test + " images · " + row.n_defects + " defective";
    byId("zeroDelta").textContent =
      (Number(row.delta) > 0 ? "+" : "") + Number(row.delta).toFixed(3);
    byId("zeroInterval").textContent =
      "95% interval   " + Number(row.low).toFixed(3) + " to " + Number(row.high).toFixed(3);
    byId("zeroFinding").textContent = ranked[0][0] + " ranked defects best";
    let detail = mean
      ? "Each product has equal weight. Select a product to see how the ranking changes."
      : "The prompts include “a photo of a normal " +
        row.category +
        "” and “a photo of a damaged " +
        row.category +
        "”.";
    if (Number(row.low) <= 0 && Number(row.high) >= 0)
      detail +=
        " The interval includes zero, so the difference between the CLIP methods is uncertain.";
    byId("zeroExplanation").textContent = detail;
  }
  select.onchange = render;
  render();
}

function buildAcquisition(rows) {
  const kind = byId("shiftKind");
  let severity = "3";
  let extra = "0";

  function display() {
    const subset = rows.filter((row) => row.corruption === kind.value && row.severity === severity);
    const recovery = subset.some((row) => row.k === "8");
    byId("extraGroup").hidden = !recovery;
    if (!recovery) extra = "0";
    for (const [group, value] of [
      ["severity", severity],
      ["extra", extra],
    ]) {
      for (const button of byId(group).children)
        button.setAttribute("aria-pressed", String(button.value === value));
    }
    const augmented = extra !== "0";
    byId("metricLabel").textContent = augmented ? "AUROC change" : "Good flagged / 1,000";
    const ranking = byId("shiftRanking");
    ranking.replaceChildren();
    const selected = subset.filter((row) => row.k === extra).sort((a, b) => b.mean - a.mean);
    for (const row of selected) {
      const entry = document.createElement("div");
      entry.className = "shift-grid";
      const label = document.createElement("strong");
      label.textContent = names[row.backbone];
      const track = document.createElement("i");
      const bar = document.createElement("b");
      bar.style.width = Number(row.mean) * 100 + "%";
      track.append(bar);
      if (augmented) {
        const marker = document.createElement("em");
        marker.style.left = (Number(row.mean) - Number(row.change)) * 100 + "%";
        track.append(marker);
      }
      const score = document.createElement("span");
      score.textContent = Number(row.mean).toFixed(3);
      const result = document.createElement("span");
      result.textContent = augmented
        ? (Number(row.change) > 0 ? "+" : "") + Number(row.change).toFixed(3)
        : (Number(row.fpr) * 1000).toFixed(1);
      result.className = augmented && Number(row.change) >= 0 ? "gain" : "risk-value";
      entry.append(label, track, score, result);
      ranking.append(entry);
    }
    byId("shiftNote").textContent = augmented
      ? "Ticks mark the original bank. Bars average five draws after adding normal references with the same image change. The new banks need their own thresholds before false alarms can be measured."
      : "The reference bank and thresholds use clean images. The last column counts false alarms per 1,000 good parts. " +
        (recovery
          ? "Add shifted references above to see whether separation improves."
          : "Added references were tested for blur and brightness at severity 3.");
  }
  function buttons(group, values, choose) {
    for (const k of values) {
      const button = document.createElement("button");
      button.value = button.textContent = String(k);
      button.onclick = () => {
        choose(button.value);
        display();
      };
      byId(group).append(button);
    }
  }
  buttons("severity", [1, 2, 3, 4, 5], (value) => {
    severity = value;
  });
  buttons("extra", [0, 1, 4, 8], (value) => {
    extra = value;
  });
  kind.onchange = display;
  display();
}

async function initialize() {
  const json = async (path) => (await fetch(path)).json();
  const catalog = window.preview || {
    products: await json("/catalog"),
    benchmarks: await json("/benchmarks"),
    acquisition: await json("/acquisition"),
    zeroShot: await json("/zero-shot"),
  };
  products = catalog.products;
  byId("source").textContent = preview ? "Precomputed examples" : "Local CPU inference";
  byId("modeHelp").textContent = preview
    ? "Each product shows the highest and lowest scores for both classes. Counts use the full test split. Run locally to upload an image."
    : "Uploads stay on this computer. To try a custom bank, select four distinct normal references, then upload a separate query. Custom banks have no calibrated threshold.";
  byId("local").hidden = preview;
  byId("runLocal").hidden = !preview;
  buildBenchmarks(catalog.benchmarks);
  buildAcquisition(catalog.acquisition);
  buildZeroShot(catalog.zeroShot);
  setupStudies();
  panel(false);
  byId("benchTab").disabled = false;
  buildLibrary();
  byId("loading").hidden = true;
  product("cable");
}
initialize().catch(() => {
  byId("loading").textContent = "Could not load inspection data. Reload the page to try again.";
});
