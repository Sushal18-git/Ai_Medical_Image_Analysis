// SEGMENT/DX front-end logic

function setupDropzone(zoneId, inputId, labelId) {
  const zone = document.getElementById(zoneId);
  const input = document.getElementById(inputId);
  const label = document.getElementById(labelId);
  if (!zone || !input) return;

  input.addEventListener("change", () => {
    label.textContent = input.files.length ? input.files[0].name : label.dataset.default;
  });

  ["dragover", "dragenter"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    zone.addEventListener(evt, (e) => {
      e.preventDefault();
      zone.classList.remove("drag");
    })
  );
  zone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      label.textContent = e.dataTransfer.files[0].name;
    }
  });
}

function diceClass(dice) {
  if (dice === null || dice === undefined) return "";
  if (dice >= 0.8) return "good";
  if (dice >= 0.5) return "warn";
  return "bad";
}

async function pingModelStatus() {
  const chip = document.getElementById("modelStatus");
  if (!chip) return;
  // A lightweight way to infer status: try history endpoint success as a health check.
  try {
    const res = await fetch("/api/history");
    if (res.ok) {
      chip.classList.add("ok");
      chip.innerHTML = '<span class="dot"></span> service online';
    } else {
      throw new Error("bad status");
    }
  } catch {
    chip.classList.add("fallback");
    chip.innerHTML = '<span class="dot"></span> service unreachable';
  }
}

function initConsole() {
  setupDropzone("ctDropzone", "ctFile", "ctFileLabel");
  setupDropzone("gtDropzone", "gtFile", "gtFileLabel");

  const ctLabel = document.getElementById("ctFileLabel");
  if (ctLabel) ctLabel.dataset.default = ctLabel.textContent;
  const gtLabel = document.getElementById("gtFileLabel");
  if (gtLabel) gtLabel.dataset.default = gtLabel.textContent;

  const form = document.getElementById("segForm");
  if (!form) return;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errorLine = document.getElementById("errorLine");
    errorLine.hidden = true;

    const ctInput = document.getElementById("ctFile");
    if (!ctInput.files.length) {
      errorLine.textContent = "Select a CT/MRI image before running segmentation.";
      errorLine.hidden = false;
      return;
    }

    const runBtn = document.getElementById("runBtn");
    runBtn.disabled = true;
    runBtn.querySelector(".run-btn-label").textContent = "Running inference…";
    runBtn.querySelector(".run-btn-spinner").hidden = false;

    const formData = new FormData(form);

    try {
      const res = await fetch("/api/segment", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Segmentation failed.");

      // Render original
      const origImg = document.getElementById("originalImg");
      origImg.src = data.original_url + "&t=" + Date.now();
      origImg.style.display = "block";
      document.getElementById("originalPlaceholder").style.display = "none";

      // Render overlay
      const overlayImg = document.getElementById("overlayImg");
      overlayImg.src = data.overlay_url + "&t=" + Date.now();
      overlayImg.style.display = "block";
      document.getElementById("overlayPlaceholder").style.display = "none";

      document.getElementById("methodTag").textContent = data.method;

      const diceVal = document.getElementById("diceVal");
      diceVal.textContent = data.dice === null || data.dice === undefined ? "N/A" : data.dice.toFixed(4);
      diceVal.className = "hud-val " + diceClass(data.dice);

      document.getElementById("hudPatient").textContent =
        `${data.patient_name} (${data.patient_id})`;
      document.getElementById("hudRecord").textContent = "#" + data.record_id;

      const dl = document.getElementById("hudDownloads");
      dl.hidden = false;
      document.getElementById("dlOriginal").href = `/download/original/${data.record_id}`;
      document.getElementById("dlMask").href = `/download/mask/${data.record_id}`;
      document.getElementById("dlOverlay").href = `/download/overlay/${data.record_id}`;
    } catch (err) {
      errorLine.textContent = err.message || "Something went wrong.";
      errorLine.hidden = false;
    } finally {
      runBtn.disabled = false;
      runBtn.querySelector(".run-btn-label").textContent = "Run segmentation";
      runBtn.querySelector(".run-btn-spinner").hidden = true;
    }
  });
}

function diceCellClass(dice) {
  if (dice === null || dice === undefined) return "dice-na";
  if (dice >= 0.8) return "dice-good";
  if (dice >= 0.5) return "dice-warn";
  return "dice-na";
}

async function initHistory() {
  const body = document.getElementById("historyBody");
  if (!body) return;
  try {
    const res = await fetch("/api/history");
    const rows = await res.json();
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="8" class="empty-row">No studies yet — run a segmentation from the Console.</td></tr>';
      return;
    }
    body.innerHTML = rows
      .map((r) => {
        const dice = r.dice === null || r.dice === undefined ? "—" : r.dice.toFixed(4);
        return `
        <tr>
          <td class="mono">${r.id}</td>
          <td>${escapeHtml(r.patient_name)}</td>
          <td class="mono">${escapeHtml(r.patient_id)}</td>
          <td class="mono">${r.created_at}</td>
          <td>${escapeHtml(r.method)}</td>
          <td class="mono ${diceCellClass(r.dice)}">${dice}</td>
          <td><img class="thumb" src="/download/overlay/${r.id}?inline=1" alt="overlay thumbnail"></td>
          <td class="file-links">
            <a href="/download/original/${r.id}">orig</a>
            <a href="/download/mask/${r.id}">mask</a>
            <a href="/download/overlay/${r.id}">overlay</a>
          </td>
        </tr>`;
      })
      .join("");
  } catch {
    body.innerHTML = '<tr><td colspan="8" class="empty-row">Could not load study log.</td></tr>';
  }
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

document.addEventListener("DOMContentLoaded", () => {
  pingModelStatus();
  initConsole();
  initHistory();
});
