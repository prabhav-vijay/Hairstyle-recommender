(() => {
  "use strict";

  const MAX_BYTES = 15 * 1024 * 1024;
  const ALLOWED_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
  const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];

  const SECTIONS = [
    "FACE SHAPE ANALYSIS",
    "RECOMMENDED HAIRSTYLES",
    "GROOMING ADVICE",
    "HAIR CARE & PRODUCTS",
    "STYLING TIPS",
  ];

  const SECTION_LABELS = [
    "Face shape analysis",
    "Recommended hairstyles",
    "Grooming advice",
    "Hair care & products",
    "Styling tips",
  ];

  const SECTION_PATTERN = new RegExp(
    `(^|\\n)\\s*(${SECTIONS.map(escapeRegExp).join("|")})\\s*:?\\s*`,
    "gi",
  );

  const els = {
    app: byId("app"),
    dropzone: byId("dropzone"),
    fileInput: byId("file-input"),
    previewSection: byId("preview-section"),
    previewImg: byId("preview-img"),
    previewRemove: byId("preview-remove"),
    prompt: byId("user-prompt"),
    charCount: byId("char-count"),
    submit: byId("submit-btn"),
    btnLabel: byId("btn-label"),
    statusText: byId("status-text"),
    panelRight: byId("panel-right"),
    errorBanner: byId("error-banner"),
    errorMessage: byId("error-message"),
    qualityBanner: byId("quality-banner"),
    qualityMessage: byId("quality-message"),
    cachedBadge: byId("cached-badge"),
    tryAnother: byId("try-another-btn"),
    healthBadge: byId("health-badge"),
    healthText: byId("health-text"),
  };

  const cards = SECTIONS.map((_, index) => ({
    card: byId(`card-${index}`),
    label: byId(`card-label-${index}`),
    status: byId(`card-status-${index}`),
    body: byId(`card-body-${index}`),
  }));

  const state = {
    selectedFile: null,
    previewUrl: "",
    abortController: null,
    streamText: "",
    activeSection: 0,
    isBusy: false,
    requestId: 0,
    scrollFrame: 0,
    reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  };

  init();

  function init() {
    resetResults();
    bindEvents();
    updatePromptCount();
    updateSubmitState();
    checkHealth();
  }

  function bindEvents() {
    els.dropzone.addEventListener("click", () => {
      if (!state.isBusy) els.fileInput.click();
    });

    els.dropzone.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && !state.isBusy) {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => {
      const file = els.fileInput.files && els.fileInput.files[0];
      if (file) setSelectedFile(file);
    });

    ["dragenter", "dragover"].forEach((name) => {
      els.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        if (!state.isBusy && event.dataTransfer) {
          els.dropzone.classList.add("drag-over");
        }
      });
    });

    ["dragleave", "drop"].forEach((name) => {
      els.dropzone.addEventListener(name, (event) => {
        event.preventDefault();
        els.dropzone.classList.remove("drag-over");
      });
    });

    els.dropzone.addEventListener("drop", (event) => {
      if (state.isBusy) return;
      if (!event.dataTransfer) return;

      if (event.dataTransfer.files.length !== 1) {
        showError("Please drop exactly one image file.");
        return;
      }

      const file = event.dataTransfer.files[0];
      if (file) setSelectedFile(file);
    });

    els.previewRemove.addEventListener("click", clearSelectedFile);
    els.prompt.addEventListener("input", updatePromptCount);
    els.submit.addEventListener("click", analyze);
    els.tryAnother.addEventListener("click", startOver);

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    motionQuery.addEventListener("change", () => {
      state.reducedMotion = motionQuery.matches;
    });

    window.addEventListener("beforeunload", cleanupBeforeUnload);
  }

  function byId(id) {
    const el = document.getElementById(id);
    if (!el) throw new Error(`Missing required element: #${id}`);
    return el;
  }

  function setSelectedFile(file) {
    const error = validateFile(file);
    if (error) {
      showError(error);
      clearSelectedFile();
      return;
    }

    hideError();
    state.selectedFile = file;

    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
    els.previewImg.src = state.previewUrl;
    els.previewSection.style.display = "";

    updateSubmitState();
  }

  function clearSelectedFile() {
    state.selectedFile = null;
    els.fileInput.value = "";
    els.previewImg.removeAttribute("src");
    els.previewSection.style.display = "none";

    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = "";
    }

    updateSubmitState();
  }

  function validateFile(file) {
    const name = file.name.toLowerCase();
    const hasAllowedExtension = ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));

    if (!hasAllowedExtension || (file.type && !ALLOWED_TYPES.has(file.type))) {
      return "Please upload a JPG, PNG, or WebP image.";
    }

    if (file.size === 0) {
      return "The selected image is empty.";
    }

    if (file.size > MAX_BYTES) {
      return "That image is larger than 15 MB. Please choose a smaller file.";
    }

    return "";
  }

  function updatePromptCount() {
    els.charCount.textContent = String(els.prompt.value.length);
  }

  function updateSubmitState() {
    els.submit.disabled = !state.selectedFile || state.isBusy;
  }

  async function checkHealth() {
    setHealth("checking", "Checking...");

    try {
      const response = await fetch("/health", {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      const data = await response.json().catch(() => ({}));

      if (!response.ok || !data.ollama) {
        setHealth("error", "Ollama offline");
        return;
      }

      const models = data.models || {};
      const missing = Object.entries(models)
        .filter(([, installed]) => !installed)
        .map(([name]) => name);

      if (missing.length) {
        setHealth("error", "Model missing");
      } else {
        setHealth("ready", "Ready");
      }
    } catch {
      setHealth("error", "Backend offline");
    }
  }

  function setHealth(status, text) {
    els.healthBadge.classList.toggle("ready", status === "ready");
    els.healthBadge.classList.toggle("error", status === "error");
    els.healthText.textContent = text;
  }

  async function analyze() {
    if (!state.selectedFile || state.isBusy) return;

    const requestId = ++state.requestId;
    state.abortController = new AbortController();
    state.isBusy = true;
    state.streamText = "";
    state.activeSection = 0;

    resetResults();
    hideError();
    hideQualityWarning();
    setAppState("loading");
    setBusyUi(true);
    setStatus("Preparing upload...");
    markActive(0);

    const formData = new FormData();
    formData.append("image", state.selectedFile);
    formData.append("user_prompt", els.prompt.value.trim());

    try {
      const response = await fetch("/analyze", {
        method: "POST",
        body: formData,
        signal: state.abortController.signal,
        headers: { Accept: "text/event-stream, application/json" },
      });

      if (!response.ok) {
        throw new Error(await readHttpError(response));
      }

      if (!response.body) {
        throw new Error("The browser could not open the response stream.");
      }

      setAppState("streaming");
      setStatus("Analysing photo and generating recommendations…");
      await readSseStream(response.body, requestId);
    } catch (error) {
      if (isCurrentRequest(requestId) && error.name !== "AbortError") {
        finishWithError(error.message || "Analysis failed. Please try again.");
      }
    } finally {
      if (isCurrentRequest(requestId)) {
        state.abortController = null;
        state.isBusy = false;
        setBusyUi(false);
        updateSubmitState();
      }
    }
  }

  async function readHttpError(response) {
    const fallback = `Request failed with HTTP ${response.status}.`;
    const contentType = response.headers.get("content-type") || "";

    if (contentType.includes("application/json")) {
      const data = await response.json().catch(() => null);
      return (data && data.error) || fallback;
    }

    const text = await response.text().catch(() => "");
    return text.trim() || fallback;
  }

  async function readSseStream(stream, requestId) {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (isCurrentRequest(requestId)) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const messages = buffer.split("\n\n");
        buffer = messages.pop() || "";

        for (const message of messages) {
          const data = parseSseMessage(message);
          if (data !== null && handleSseData(data) !== "continue") {
            await reader.cancel().catch(() => {});
            return;
          }
        }
      }

      buffer += decoder.decode(undefined, { stream: false });
      if (buffer.trim() && isCurrentRequest(requestId)) {
        const data = parseSseMessage(buffer);
        if (data !== null) handleSseData(data);
      }
    } finally {
      reader.releaseLock();
    }
  }

  function parseSseMessage(message) {
    const lines = message.split(/\r?\n/);
    const dataLines = lines
      .filter((line) => line.startsWith("data:"))
      .map((line) => {
        const value = line.slice(5);
        return value.startsWith(" ") ? value.slice(1) : value;
      });

    if (!dataLines.length) return null;
    return dataLines.join("\n").replace(/\\n/g, "\n");
  }

  function handleSseData(data) {
    if (data === "[DONE]") {
      finishSuccessfully();
      return "done";
    }

    if (data === "[CACHED]") {
      els.cachedBadge.style.display = "";
      setStatus("Using cached face and vision analysis...");
      return "continue";
    }

    if (data.startsWith("[WARNING]")) {
      const message = data.slice("[WARNING]".length).trim();
      showQualityWarning(message);
      return "continue";
    }

    if (data.startsWith("[ERROR]")) {
      const message = data.slice("[ERROR]".length).trim();
      finishWithError(message || "Analysis failed. Please try again.");
      return "error";
    }

    setStatus("Model is generating recommendations…");
    state.streamText += data;
    renderStreamText();
    return "continue";
  }

  function renderStreamText() {
    const parsed = parseSections(state.streamText);
    state.activeSection = parsed.activeIndex;

    parsed.sections.forEach((text, index) => {
      renderCardBody(index, cleanSectionText(text), index === state.activeSection);
    });

    cards.forEach((_, index) => {
      if (index < state.activeSection && parsed.sections[index].trim()) {
        markDone(index);
      } else if (index === state.activeSection) {
        markActive(index);
      } else {
        markWaiting(index);
      }
    });

    scrollActiveCardIntoView();
  }

  function parseSections(text) {
    const matches = [];
    SECTION_PATTERN.lastIndex = 0;

    let match;
    while ((match = SECTION_PATTERN.exec(text)) !== null) {
      const header = match[2].toUpperCase();
      const index = SECTIONS.indexOf(header);
      matches.push({
        index,
        start: match.index,
        contentStart: SECTION_PATTERN.lastIndex,
      });
    }

    const sections = Array(SECTIONS.length).fill("");

    if (!matches.length) {
      sections[0] = text;
      return { sections, activeIndex: 0 };
    }

    matches.forEach((current, pos) => {
      const next = matches[pos + 1];
      sections[current.index] = text.slice(
        current.contentStart,
        next ? next.start : text.length,
      );
    });

    return {
      sections,
      activeIndex: matches[matches.length - 1].index,
    };
  }

  function cleanSectionText(text) {
    return text
      .replace(/^\s*:\s*/, "")
      .replace(/\n{3,}/g, "\n\n")
      .trimStart();
  }

  function renderCardBody(index, text, withCursor) {
    const body = cards[index].body;
    body.textContent = text;

    if (withCursor && state.isBusy) {
      const cursor = document.createElement("span");
      cursor.className = "stream-cursor";
      cursor.setAttribute("aria-hidden", "true");
      body.appendChild(cursor);
    }

    body.scrollTop = body.scrollHeight;
  }

  function resetResults() {
    state.streamText = "";
    state.activeSection = 0;

    els.cachedBadge.style.display = "none";
    hideQualityWarning();
    els.panelRight.setAttribute("aria-busy", "false");

    cards.forEach((entry, index) => {
      entry.label.textContent = SECTION_LABELS[index];
      entry.body.textContent = "";
      markWaiting(index);
    });
  }

  function markWaiting(index) {
    const entry = cards[index];
    entry.card.classList.remove("active", "done");
    clearStatusIcon(entry.status);
  }

  function markActive(index) {
    cards.forEach((entry, cardIndex) => {
      entry.card.classList.toggle("active", cardIndex === index);
      if (cardIndex === index) {
        entry.card.classList.remove("done");
        replaceStatusIcon(entry.status, createSpinner());
      }
    });
  }

  function markDone(index) {
    const entry = cards[index];
    entry.card.classList.remove("active");
    entry.card.classList.add("done");
    replaceStatusIcon(entry.status, createCheckmark());
  }

  function finishSuccessfully() {
    cards.forEach((entry, index) => {
      renderCardBody(index, cleanSectionText(entry.body.textContent), false);
      if (entry.body.textContent.trim()) markDone(index);
      else markWaiting(index);
    });

    setStatus("");
    setAppState("done");
    els.panelRight.setAttribute("aria-busy", "false");
  }

  function finishWithError(message) {
    showError(message);
    setStatus("");
    setAppState("error");
    els.panelRight.setAttribute("aria-busy", "false");
  }

  function setBusyUi(isBusy) {
    els.panelRight.setAttribute("aria-busy", String(isBusy));
    els.submit.disabled = isBusy || !state.selectedFile;
    els.btnLabel.textContent = isBusy ? "Analysing" : "Analyse";
    els.fileInput.disabled = isBusy;
    els.prompt.disabled = isBusy;
  }

  function setStatus(text) {
    els.statusText.textContent = text;
  }

  function setAppState(nextState) {
    els.app.dataset.state = nextState;
  }

  function showError(message) {
    els.errorMessage.textContent = message;
    els.errorBanner.style.display = "";
  }

  function hideError() {
    els.errorMessage.textContent = "";
    els.errorBanner.style.display = "none";
    if (els.app.dataset.state === "error") setAppState("idle");
  }

  function showQualityWarning(message) {
    els.qualityMessage.textContent = message;
    els.qualityBanner.style.display = "";
  }

  function hideQualityWarning() {
    els.qualityMessage.textContent = "";
    els.qualityBanner.style.display = "none";
  }

  function startOver() {
    state.requestId += 1;
    if (state.abortController) state.abortController.abort();
    state.abortController = null;
    state.isBusy = false;
    setBusyUi(false);
    clearSelectedFile();
    resetResults();
    hideError();
    hideQualityWarning();
    setStatus("");
    setAppState("idle");
    updateSubmitState();
  }

  function scrollActiveCardIntoView() {
    if (state.scrollFrame) return;

    state.scrollFrame = window.requestAnimationFrame(() => {
      state.scrollFrame = 0;
      scrollActiveCardNow();
    });
  }

  function scrollActiveCardNow() {
    const active = cards[state.activeSection] && cards[state.activeSection].card;
    if (!active) return;

    active.scrollIntoView({
      block: "nearest",
      behavior: state.reducedMotion ? "auto" : "smooth",
    });
  }

  function isCurrentRequest(requestId) {
    return requestId === state.requestId;
  }

  function escapeRegExp(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function replaceStatusIcon(container, icon) {
    clearStatusIcon(container);
    container.appendChild(icon);
  }

  function clearStatusIcon(container) {
    container.replaceChildren();
  }

  function createSpinner() {
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");
    return spinner;
  }

  function createCheckmark() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");

    svg.classList.add("checkmark");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "2");
    svg.setAttribute("aria-hidden", "true");
    path.setAttribute("d", "M4.5 12.75l6 6 9-13.5");

    svg.appendChild(path);
    return svg;
  }

  function cleanupBeforeUnload() {
    if (state.abortController) state.abortController.abort();
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  }
})();
