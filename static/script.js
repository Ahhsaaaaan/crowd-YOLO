// ======================================
// SERVER-SENT EVENTS (STATS STREAM)
// ======================================
const source = new EventSource("/stats");

// ======================================
// MOVEMENT NOTIFICATION STATE
// ======================================
let movementTimeout = null;
let lastMovementKey = null;

// How long the notification stays (ms)
const MOVEMENT_DISPLAY_TIME = 5000;

source.onmessage = (event) => {
  const data = JSON.parse(event.data);

  const zones = ["z1", "z2", "z3", "z4"];

  // ======================================
  // ZONE STATS + GRID ALERTS
  // ======================================
  zones.forEach((z) => {
    const percent = Math.round(data.zones[z].density * 100);

    // Bottom stats
    const valEl = document.getElementById(`${z}-val`);
    if (valEl) valEl.innerText = percent + "%";

    // Grid overlay alert
    const overlay = document.querySelector(`.${z}`);
    if (!overlay) return;

    if (percent >= 70) {
      overlay.innerText = "ALERT";
      overlay.style.color = "#ff3333";
      overlay.style.fontWeight = "900";
      overlay.style.fontSize = "1.6rem";
      overlay.style.textShadow = "0 0 10px rgba(255,0,0,0.85)";
    } else {
      overlay.innerText = "";
      overlay.style.textShadow = "none";
    }
  });

  // ======================================
  // GLOBAL STATS
  // ======================================
  document.getElementById("avg-density-val").innerText =
    data.total.density.toFixed(2);

  document.getElementById("total-count-val").innerText =
    data.total.count;

  // ======================================
  // GLOBAL DENSITY BAR
  // ======================================
  const load = Math.min(data.total.density * 100, 100);
  const bar = document.getElementById("globalFill");

  bar.style.height = load + "%";
  bar.className =
    load < 40
      ? "w-full bg-green-500 transition-all duration-500"
      : load < 70
      ? "w-full bg-yellow-400 transition-all duration-500"
      : "w-full bg-red-500 transition-all duration-500";

  // ======================================
  // VARIANCE-BASED MOVEMENT NOTIFICATION
  // ======================================
  const log = document.getElementById("movementLog");
  const move = data.movement;

  // Debug logging
  console.log("Movement data:", move);

  if (log && move && move.target) {
    const target = move.target.toUpperCase();
    const sources =
      move.sources && move.sources.length
        ? move.sources.map(z => z.toUpperCase()).join(", ")
        : null;

    const confidence = move.confidence ?? 0;
    
    console.log(`Movement detected: ${sources || 'ANY'} → ${target} (confidence: ${confidence})`);

    // Unique key to prevent spam
    const movementKey = `${sources || "ANY"}->${target}`;

    // Show if it's new OR has any meaningful confidence
    if (movementKey !== lastMovementKey || confidence >= 0.2) {
      lastMovementKey = movementKey;

      log.innerText = sources
        ? `Predicting movement from ${sources} → ${target} (${Math.round(confidence * 100)}%)`
        : `Predicting movement toward ${target} (${Math.round(confidence * 100)}%)`;

      // Style based on confidence
      log.className =
        confidence >= 0.4
          ? "fixed top-4 left-1/2 -translate-x-1/2 z-50 px-6 py-3 rounded-xl font-bold shadow-lg bg-red-500/90 text-white"
          : "fixed top-4 left-1/2 -translate-x-1/2 z-50 px-6 py-3 rounded-xl font-bold shadow-lg bg-yellow-400/90 text-black";

      log.classList.remove("hidden");

      // Reset timer
      if (movementTimeout) clearTimeout(movementTimeout);

      movementTimeout = setTimeout(() => {
        log.classList.add("hidden");
        lastMovementKey = null;
      }, MOVEMENT_DISPLAY_TIME);
    }
  }
};

// ======================================
// VIDEO UPLOAD
// ======================================
const uploadInput = document.getElementById("videoUpload");
const uploadSection = document.getElementById("uploadSection");
const mainContent = document.getElementById("mainContent");

if (uploadInput) {
  uploadInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("video", file);

    await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    // Start processing
    await fetch("/start", { method: "POST" });

    // Show main content, hide upload
    uploadSection.classList.add("hidden");
    mainContent.classList.remove("hidden");

    alert("Video uploaded. Processing started.");
  });
}

// ======================================
// PAUSE / RESUME / STOP
// ======================================
const pauseBtn = document.getElementById("pauseBtn");
const resumeBtn = document.getElementById("resumeBtn");
const stopBtn = document.getElementById("stopBtn");

if (pauseBtn) pauseBtn.onclick = () => fetch("/pause", { method: "POST" });
if (resumeBtn) resumeBtn.onclick = () => fetch("/resume", { method: "POST" });

if (stopBtn) {
  stopBtn.onclick = async () => {
    await fetch("/stop", { method: "POST" });
    
    // Hide main content, show upload
    mainContent.classList.add("hidden");
    uploadSection.classList.remove("hidden");
    
    // Reset upload input
    uploadInput.value = "";
    
    alert("Processing stopped. Upload a new video to continue.");
  };
}
