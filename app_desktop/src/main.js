const { invoke } = window.__TAURI__.core;

// UI Elements
let connStatusIndicator;
let connStatusText;
let activePlatformBadge;
let statusDetailText;
let logConsole;
let historyBody;

let video;
let canvas;
let ctx;

let confirmModal;
let modalGameTitle;
let modalRawOcr;
let modalBtnYes;
let modalBtnNo;
let correctionForm;
let correctionInput;
let modalCropImg;
let exportExcelBtn;

// Application State
let state = {
  modalOpen: false,
  lastReportedTitle: "",
  lastRawOcr: "",
  lastPlatform: "",
  lastCropHash: null,
  lastCropBase64: null,
  config: {
    game_corrections: {},
    image_hashes: {},
    false_positives: [],
    fuzzy_matching: { threshold: 70 }
  }
};

let tesseractWorker = null;

async function performOcr(ocrSource) {
  if (!tesseractWorker) {
    tesseractWorker = await Tesseract.createWorker("eng");
    await tesseractWorker.setParameters({
      tessedit_pageseg_mode: '6', // uniform block
      preserve_interword_spaces: '1',
    });
  }
  const { data: { text } } = await tesseractWorker.recognize(ocrSource);
  return text;
}

// Console Log Helper
function appendLog(type, text) {
  const timestamp = new Date().toLocaleTimeString();
  const line = document.createElement("div");
  line.className = `log-line ${type}`;
  line.textContent = `[${timestamp}] ${text}`;
  logConsole.appendChild(line);
  logConsole.scrollTop = logConsole.scrollHeight;
}

// Update Platform UI Badge
function updatePlatformBadge(platform) {
  activePlatformBadge.textContent = platform || "—";
  activePlatformBadge.className = "platform-badge";
  
  const cleanPlat = (platform || "").toUpperCase();
  if (cleanPlat === "SWITCH" || cleanPlat === "SWITCH2") {
    activePlatformBadge.classList.add("platform-switch");
  } else if (cleanPlat === "PS5") {
    activePlatformBadge.classList.add("platform-ps5");
  } else if (cleanPlat === "XBOX") {
    activePlatformBadge.classList.add("platform-xbox");
  } else {
    activePlatformBadge.classList.add("platform-none");
  }
}

function getFranchise(title) {
  const t = title.toLowerCase();
  if (t.includes("mario") || t.includes("strikers") || t.includes("wario") || t.includes("toad") || t.includes("luigi") || t.includes("donkey kong") || t.includes("dk ")) {
    if (t.includes("mario kart")) return "Mario Kart";
    if (t.includes("odyssey") || t.includes("3d world") || t.includes("wonder") || t.includes("maker")) return "Super Mario";
    if (t.includes("luigi")) return "Luigi's Mansion";
    if (t.includes("donkey kong") || t.includes("dk ")) return "Donkey Kong";
    return "Mario / Wario";
  }
  if (t.includes("zelda") || t.includes("hyrule") || t.includes("cadence of hyrule")) {
    return "Zelda";
  }
  if (t.includes("pikmin")) {
    return "Pikmin";
  }
  if (t.includes("pokemon") || t.includes("pokémon")) {
    return "Pokémon";
  }
  if (t.includes("metroid")) {
    return "Metroid";
  }
  if (t.includes("xenoblade")) {
    return "Xenoblade";
  }
  if (t.includes("kirby")) {
    return "Kirby";
  }
  if (t.includes("smash")) {
    return "Super Smash Bros.";
  }
  if (t.includes("animal crossing")) {
    return "Animal Crossing";
  }
  if (t.includes("splatoon")) {
    return "Splatoon";
  }
  if (t.includes("fire emblem")) {
    return "Fire Emblem";
  }
  if (t.includes("sonic")) {
    return "Sonic";
  }
  if (t.includes("bayonetta")) {
    return "Bayonetta";
  }
  if (t.includes("persona") || t.includes("shin megami tensei")) {
    return "Persona / SMT";
  }
  if (t.includes("lego")) {
    return "LEGO";
  }
  if (t.includes("monster hunter")) {
    return "Monster Hunter";
  }
  if (t.includes("resident evil")) {
    return "Resident Evil";
  }
  if (t.includes("final fantasy")) {
    return "Final Fantasy";
  }
  if (t.includes("minecraft")) {
    return "Minecraft";
  }
  
  const firstWord = title.split(' ')[0];
  if (firstWord && firstWord.length > 2) {
    return firstWord.charAt(0).toUpperCase() + firstWord.slice(1).replace(/[^a-zA-Z]/g, '');
  }
  return "Other";
}

async function loadCatalog() {
  try {
    const catalog = await invoke("get_game_catalog");
    state.catalog = catalog || [];
    historyBody.innerHTML = "";
    
    state.catalog.forEach(item => {
      const row = document.createElement("tr");
      row.innerHTML = `
        <td>${item.timestamp}</td>
        <td><span class="platform-badge platform-${item.platform.toLowerCase()}">${item.platform}</span></td>
        <td><span class="platform-badge" style="background-color: var(--accent-color); font-weight: 500;">${item.franchise}</span></td>
        <td><strong>${item.title}</strong></td>
        <td><code style="font-family: var(--font-mono); color: var(--warn-color);">${item.raw_ocr}</code></td>
        <td><span class="row-verdict confirmed">CONFIRMED</span></td>
      `;
      historyBody.appendChild(row);
    });
    
    const container = document.querySelector(".table-container");
    if (container) container.scrollTop = container.scrollHeight;
  } catch (err) {
    appendLog("system", `[ERROR] Failed to load catalog: ${err}`);
  }
}

function exportCatalogToCsv() {
  const catalog = state.catalog || [];
  if (catalog.length === 0) {
    appendLog("system", "[EXPORT] Catalog is empty. Scan and confirm some games first.");
    alert("Catalog is empty!");
    return;
  }
  
  let csvContent = "\uFEFF"; // UTF-8 BOM for Excel formatting
  csvContent += "Timestamp,Platform,Franchise,Identified Title,Raw OCR\n";
  
  catalog.forEach(item => {
    const row = [
      item.timestamp,
      item.platform,
      item.franchise,
      `"${item.title.replace(/"/g, '""')}"`,
      `"${item.raw_ocr.replace(/"/g, '""')}"`
    ].join(",");
    csvContent += row + "\n";
  });
  
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.setAttribute("href", url);
  link.setAttribute("download", `game_catalog_${new Date().toISOString().slice(0, 10)}.csv`);
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  
  appendLog("system", `[EXPORT] Catalog exported successfully: ${catalog.length} games.`);
}

// Load configurations from config/game_correction.json via Tauri
async function reloadConfig() {
  try {
    const config = await invoke("get_corrections_config");
    state.config = config;
    const nCor = Object.keys(config.game_corrections || {}).length;
    const nHashes = Object.keys(config.image_hashes || {}).length;
    const nFp = (config.false_positives || []).length;
    appendLog("system", `[SYSTEM] Config loaded: ${nCor} corrections, ${nHashes} image hashes, ${nFp} false positives.`);
  } catch (err) {
    appendLog("system", `[ERROR] Failed to load config: ${err}`);
  }
}

// ── Fuzzy title matching in JavaScript ───────────────────────────────────────
function cleanOcr(text) {
  return text.toLowerCase().replace(/[^a-z0-9\s]/g, '').replace(/\s+/g, ' ').trim();
}

function levenshteinDistance(a, b) {
  const matrix = [];
  for (let i = 0; i <= b.length; i++) {
    matrix[i] = [i];
  }
  for (let j = 0; j <= a.length; j++) {
    matrix[0][j] = j;
  }
  for (let i = 1; i <= b.length; i++) {
    for (let j = 1; j <= a.length; j++) {
      if (b.charAt(i - 1) === a.charAt(j - 1)) {
        matrix[i][j] = matrix[i - 1][j - 1];
      } else {
        matrix[i][j] = Math.min(
          matrix[i - 1][j - 1] + 1, // substitution
          matrix[i][j - 1] + 1,     // insertion
          matrix[i - 1][j] + 1      // deletion
        );
      }
    }
  }
  return matrix[b.length][a.length];
}

function partialLevenshteinRatio(shortStr, longStr) {
  if (shortStr.length > longStr.length) {
    const temp = shortStr;
    shortStr = longStr;
    longStr = temp;
  }
  if (shortStr.length === 0) return 0.0;
  
  let bestScore = 0.0;
  const lenS = shortStr.length;
  const lenL = longStr.length;
  
  // Fixed-width sliding window (extremely fast & robust)
  for (let i = 0; i <= lenL - lenS; i++) {
    const subStr = longStr.substring(i, i + lenS);
    const dist = levenshteinDistance(shortStr, subStr);
    const score = 1.0 - dist / lenS;
    if (score > bestScore) {
      bestScore = score;
    }
  }
  return bestScore;
}

function buildDictionary() {
  const dictionary = new Set();
  const corrections = state.config.game_corrections || {};
  
  // Extract words from corrections keys and values
  for (const key of Object.keys(corrections)) {
    const cleanKey = cleanOcr(key);
    for (const word of cleanKey.split(/\s+/)) {
      if (word.length >= 3) dictionary.add(word);
    }
  }
  
  for (const val of Object.values(corrections)) {
    const cleanVal = cleanOcr(val);
    for (const word of cleanVal.split(/\s+/)) {
      if (word.length >= 3) dictionary.add(word);
    }
  }
  
  return Array.from(dictionary);
}

function correctOcrWithDictionary(cleanedOcr, dictWords) {
  const words = cleanedOcr.split(/\s+/);
  const corrected = words.map(word => {
    if (word.length < 3) return word;
    if (dictWords.includes(word)) return word; // Already valid
    
    let bestWord = word;
    let bestDist = 999;
    
    for (const dictWord of dictWords) {
      // Skip words with very different lengths
      if (Math.abs(dictWord.length - word.length) > 2) continue;
      
      const dist = levenshteinDistance(word, dictWord);
      if (dist < bestDist) {
        bestDist = dist;
        bestWord = dictWord;
      }
    }
    
    // Threshold: allow 1 edit for len 3-4, 2 edits for len 5-7, 3 edits for len 8+
    const maxAllowedDist = word.length <= 4 ? 1 : (word.length <= 7 ? 2 : 3);
    if (bestDist <= maxAllowedDist) {
      return bestWord;
    }
    return word;
  });
  return corrected.join(" ");
}

function hammingDistance(hex1, hex2) {
  if (!hex1 || !hex2 || hex1.length !== 16 || hex2.length !== 16) return 999;
  let count = 0;
  for (let i = 0; i < 16; i++) {
    const val = parseInt(hex1[i], 16) ^ parseInt(hex2[i], 16);
    let v = val;
    while (v > 0) {
      if (v & 1) count++;
      v >>= 1;
    }
  }
  return count;
}

function matchGameTitle(ocrText) {
  const cleanedOcr = cleanOcr(ocrText);
  if (cleanedOcr.length < 3) return { action: "ignore", match: null };

  const falsePositives = state.config.false_positives || [];
  if (falsePositives.includes(cleanedOcr)) {
    return { action: "ignore", match: null };
  }

  const corrections = state.config.game_corrections || {};
  const uniqueGames = Array.from(new Set(Object.values(corrections)));
  const threshold = (state.config.fuzzy_matching?.threshold || 70) / 100.0;

  // 1. Exact match in corrections on raw cleaned OCR
  if (corrections[cleanedOcr]) {
    return { action: "match", match: corrections[cleanedOcr] };
  }

  // Build spelling correction dictionary dynamically
  const dictWords = buildDictionary();
  const correctedOcr = correctOcrWithDictionary(cleanedOcr, dictWords);

  // 2. Try Exact match on the spell-corrected text
  if (corrections[correctedOcr]) {
    return { action: "match", match: corrections[correctedOcr] };
  }

  // 3. Substring matching (case-insensitive cleaned) on raw and corrected OCR
  for (const game of uniqueGames) {
    const cleanedGame = cleanOcr(game);
    if (cleanedGame.length >= 4 && (
      cleanedOcr.includes(cleanedGame) || cleanedGame.includes(cleanedOcr) ||
      correctedOcr.includes(cleanedGame) || cleanedGame.includes(correctedOcr)
    )) {
      return { action: "match", match: game };
    }
  }
  for (const rawOcrKey of Object.keys(corrections)) {
    const cleanedKey = cleanOcr(rawOcrKey);
    if (cleanedKey.length >= 4 && (
      cleanedOcr.includes(cleanedKey) || cleanedKey.includes(cleanedOcr) ||
      correctedOcr.includes(cleanedKey) || cleanedKey.includes(correctedOcr)
    )) {
      return { action: "match", match: corrections[rawOcrKey] };
    }
  }

  // 4. Partial Levenshtein Ratio (Sliding Window) Match on raw and corrected OCR
  let bestMatch = null;
  let bestScore = 0.0;

  for (const game of uniqueGames) {
    const cleanedGame = cleanOcr(game);
    const scoreRaw = partialLevenshteinRatio(cleanedGame, cleanedOcr);
    const scoreCorrected = partialLevenshteinRatio(cleanedGame, correctedOcr);
    const score = Math.max(scoreRaw, scoreCorrected);
    if (score > bestScore) {
      bestScore = score;
      bestMatch = game;
    }
  }

  for (const rawOcrKey of Object.keys(corrections)) {
    const cleanedKey = cleanOcr(rawOcrKey);
    const scoreRaw = partialLevenshteinRatio(cleanedKey, cleanedOcr);
    const scoreCorrected = partialLevenshteinRatio(cleanedKey, correctedOcr);
    const score = Math.max(scoreRaw, scoreCorrected);
    if (score > bestScore) {
      bestScore = score;
      bestMatch = corrections[rawOcrKey];
    }
  }

  if (bestScore >= threshold) {
    return { action: "match", match: bestMatch };
  }

  return { action: "raw", match: ocrText };
}

// ── Close modal and send command to sensor node ──────────────────────────────
async function resolveConfirmation(verdict, feedbackArg = "") {
  state.modalOpen = false;
  confirmModal.classList.remove("active");
  correctionInput.value = "";
  
  try {
    const cleanedOcrKey = cleanOcr(state.lastRawOcr);
    
    if (verdict === "confirm") {
      await invoke("save_correction_to_config", {
        rawOcr: cleanedOcrKey,
        correctedName: state.lastReportedTitle,
        imageHash: state.lastCropHash
      });
      appendLog("feedback", `[CONFIRMED] '${state.lastReportedTitle}'`);
      
      const franchise = getFranchise(state.lastReportedTitle);
      const timeStr = new Date().toLocaleTimeString();
      await invoke("add_to_catalog", {
        timestamp: timeStr,
        platform: state.lastPlatform,
        franchise: franchise,
        title: state.lastReportedTitle,
        rawOcr: state.lastRawOcr
      });
      
      statusDetailText.className = "status-text-matched";
      statusDetailText.innerHTML = `✅ Confirmed: <strong>${state.lastReportedTitle}</strong>`;
    } else if (verdict === "reject") {
      await invoke("save_false_positive_to_config", { rawOcr: cleanedOcrKey });
      appendLog("feedback", `[REJECTED] Raw OCR marked false positive: '${state.lastRawOcr}'`);
      
      statusDetailText.className = "status-text-scanning";
      statusDetailText.innerHTML = `❌ Rejected. Teach correct game title below.`;
    } else if (verdict === "learn") {
      await invoke("save_correction_to_config", {
        rawOcr: cleanedOcrKey,
        correctedName: feedbackArg,
        imageHash: state.lastCropHash
      });
      appendLog("feedback", `[LEARNED] '${state.lastRawOcr}' -> '${feedbackArg}'`);
      
      const franchise = getFranchise(feedbackArg);
      const timeStr = new Date().toLocaleTimeString();
      await invoke("add_to_catalog", {
        timestamp: timeStr,
        platform: state.lastPlatform,
        franchise: franchise,
        title: feedbackArg,
        rawOcr: state.lastRawOcr
      });
      
      statusDetailText.className = "status-text-matched";
      statusDetailText.innerHTML = `🎓 Learned: <strong>${feedbackArg}</strong>`;
    }

    // Save Cover Image to config directory
    if (state.lastCropHash && state.lastCropBase64) {
      const saveTitle = (verdict === "learn") ? feedbackArg : state.lastReportedTitle;
      try {
        await invoke("save_cover_image", {
          hash: state.lastCropHash,
          title: saveTitle,
          cropBase64: state.lastCropBase64
        });
        appendLog("feedback", `[IMAGE SAVED] Saved cover picture to covers/ folder.`);
      } catch (imgErr) {
        appendLog("system", `[ERROR] Failed to save cover image: ${imgErr}`);
      }
    }

    await reloadConfig();
    await loadCatalog();
  } catch (err) {
    appendLog("system", `[ERROR] Failed to save config or catalog: ${err}`);
  }
}

// ── Main Frame Processing loop ──────────────────────────────────────────────
async function processFrameLoop() {
  if (state.modalOpen || video.paused || video.ended) {
    setTimeout(processFrameLoop, 300);
    return;
  }

  // Draw camera frame to hidden capture canvas
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  try {
    const b64 = canvas.toDataURL("image/jpeg", 0.75);
    const res = await invoke("process_frame", { imageBase64: b64 });
    
    if (res.detected && res.platform === "SWITCH") {
      // Pause loop while verifying
      state.modalOpen = true;
      updatePlatformBadge("SWITCH");
      
      // Store crop assets in state
      state.lastCropHash = res.crop_hash;
      state.lastCropBase64 = res.crop_base64;
      state.lastPlatform = "SWITCH";
      
      const ocrSource = "data:image/png;base64," + res.crop_base64;

      // ── 1. Check for immediate image hash match (Tesseract Bypass) ────────
      const imageHashes = state.config.image_hashes || {};
      let bestHashMatch = null;
      let minDistance = 999;
      
      for (const [savedHash, title] of Object.entries(imageHashes)) {
        const distance = hammingDistance(res.crop_hash, savedHash);
        if (distance < minDistance) {
          minDistance = distance;
          bestHashMatch = title;
        }
      }

      if (minDistance <= 12 && bestHashMatch) {
        appendLog("match", `[IMAGE MATCH] Linked cover directly (diff: ${minDistance}/64): '${bestHashMatch}'`);
        
        state.lastReportedTitle = bestHashMatch;
        state.lastRawOcr = `[Image Hash Match: ${res.crop_hash}]`;

        // Display confirmation overlay
        modalGameTitle.textContent = bestHashMatch;
        modalRawOcr.textContent = `Matched by cover similarity (diff: ${minDistance}/64)`;
        modalCropImg.src = ocrSource;
        confirmModal.classList.add("active");

        statusDetailText.className = "status-text-scanning";
        statusDetailText.innerHTML = `⏳ Verification needed: <strong>${bestHashMatch}</strong>`;
        return;
      }

      // ── 2. Run WebAssembly Tesseract.js OCR as fallback ────────────────────
      statusDetailText.className = "status-text-scanning";
      statusDetailText.innerHTML = "⏳ Running Wasm OCR...";
      appendLog("detect", "[DETECT] Cover identified by ResNet. Extracting text...");

      performOcr(ocrSource)
        .then((text) => {
          const rawOcr = text.trim().replace(/\n/g, ' ');
          if (!rawOcr || rawOcr.length < 3) {
            appendLog("system", "[OCR] Read too short or blank, ignoring.");
            state.modalOpen = false;
            updatePlatformBadge("—");
            statusDetailText.innerHTML = "🔍 Scanning feed...";
            return;
          }

          appendLog("raw", `[OCR READ] Raw text: '${rawOcr}'`);
          const matchResult = matchGameTitle(rawOcr);

          if (matchResult.action === "ignore") {
            appendLog("system", `[FUZZY] Ignored false positive raw OCR: '${rawOcr}'`);
            state.modalOpen = false;
            updatePlatformBadge("—");
            statusDetailText.innerHTML = "🔍 Scanning feed...";
            return;
          }

          let displayTitle = "";
          if (matchResult.action === "match") {
            displayTitle = matchResult.match;
            appendLog("match", `[FUZZY MATCH] Linked: '${rawOcr}' -> '${displayTitle}'`);
          } else {
            // raw ocr fallback title cased
            displayTitle = rawOcr.split(' ').map(w => w.charAt(0).toUpperCase() + w.slice(1)).join(' ');
          }

          state.lastReportedTitle = displayTitle;
          state.lastRawOcr = rawOcr;

          // Display confirmation overlay
          modalGameTitle.textContent = displayTitle;
          modalRawOcr.textContent = `"${rawOcr}"`;
          modalCropImg.src = ocrSource;
          confirmModal.classList.add("active");

          statusDetailText.className = "status-text-scanning";
          statusDetailText.innerHTML = `⏳ Verification needed: <strong>${displayTitle}</strong>`;
        })
        .catch(err => {
          appendLog("system", `[OCR ERROR] Tesseract failed: ${err}`);
          state.modalOpen = false;
          updatePlatformBadge("—");
          statusDetailText.innerHTML = "🔍 Scanning feed...";
        });
    } else {
      // No Switch box detected
      updatePlatformBadge("—");
      statusDetailText.className = "status-text-scanning";
      statusDetailText.innerHTML = "🔍 Scanning feed for Switch cases...";
    }
  } catch (err) {
    appendLog("system", `[ANALYSIS ERROR] ${err}`);
  }

  // Throttle frame captures to ~3 frames per second (keeps CPU usage very low)
  setTimeout(processFrameLoop, 300);
}

// ── Mount View Bindings ──────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  connStatusIndicator = document.getElementById("conn-status").querySelector(".status-indicator");
  connStatusText = document.getElementById("conn-status").querySelector(".status-text");
  activePlatformBadge = document.getElementById("active-platform");
  statusDetailText = document.getElementById("status-detail-text");
  logConsole = document.getElementById("log-console");
  historyBody = document.getElementById("history-body");
  
  video = document.getElementById("webcam-feed");
  canvas = document.getElementById("capture-canvas");
  ctx = canvas.getContext("2d");
  
  confirmModal = document.getElementById("confirm-modal");
  modalGameTitle = document.getElementById("modal-game-title");
  modalRawOcr = document.getElementById("modal-raw-ocr");
  modalBtnYes = document.getElementById("modal-btn-yes");
  modalBtnNo = document.getElementById("modal-btn-no");
  correctionForm = document.getElementById("correction-form");
  correctionInput = document.getElementById("correction-input");
  modalCropImg = document.getElementById("modal-crop-img");
  exportExcelBtn = document.getElementById("export-excel-btn");
  
  // Setup button listeners
  modalBtnYes.addEventListener("click", () => resolveConfirmation("confirm"));
  modalBtnNo.addEventListener("click", () => resolveConfirmation("reject"));
  exportExcelBtn.addEventListener("click", exportCatalogToCsv);
  
  correctionForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const correctVal = correctionInput.value.trim();
    if (correctVal) {
      resolveConfirmation("learn", correctVal);
    }
  });
  
  document.getElementById("clear-history-btn").addEventListener("click", async () => {
    try {
      await invoke("clear_game_catalog");
      await loadCatalog();
      appendLog("system", "Game catalog database cleared.");
    } catch (err) {
      appendLog("system", `[ERROR] Failed to clear catalog: ${err}`);
    }
  });
  
  document.getElementById("clear-logs-btn").addEventListener("click", () => {
    logConsole.innerHTML = "";
    appendLog("system", "Log console cleared.");
  });
  
  // Add Keyboard Hotkey Support (Y / N)
  window.addEventListener("keydown", (e) => {
    if (state.modalOpen) {
      if (document.activeElement === correctionInput) {
        return;
      }
      
      const key = e.key.toLowerCase();
      if (key === "y") {
        resolveConfirmation("confirm");
      } else if (key === "n") {
        resolveConfirmation("reject");
      }
    }
  });

  // Load configs, load catalog & start camera
  Promise.all([reloadConfig(), loadCatalog()]).then(() => {
    navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" }
    })
    .then((stream) => {
      video.srcObject = stream;
      appendLog("system", "[SYSTEM] Webcam capture streaming started.");
      connStatusIndicator.className = "status-indicator online";
      connStatusText.textContent = "100% RUST ENGINE";
      
      // Start processing loop
      processFrameLoop();
    })
    .catch((err) => {
      appendLog("system", `[CAMERA ERROR] Webcam access failed: ${err}`);
      connStatusIndicator.className = "status-indicator offline";
      connStatusText.textContent = "CAMERA ERROR";
      statusDetailText.innerHTML = "🔴 <strong>Webcam access denied.</strong> Check macOS camera permissions.";
    });
  });
});
