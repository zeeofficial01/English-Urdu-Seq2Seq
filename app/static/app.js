(() => {
  "use strict";

  const DEFAULT_MAX_CHARS = 500;
  const state = {
    maxChars: DEFAULT_MAX_CHARS,
    translation: "",
    loading: false,
    controller: null,
    requestId: 0,
    toastTimer: null,
    copyResetTimer: null,
  };

  const els = {};

  function cacheElements() {
    els.sourceText = document.getElementById("sourceText");
    els.charCounter = document.getElementById("charCounter");
    els.clearButton = document.getElementById("clearButton");
    els.translateButton = document.getElementById("translateButton");
    els.translateLabel = document.getElementById("translateLabel");
    els.copyButton = document.getElementById("copyButton");
    els.copyLabel = document.getElementById("copyLabel");
    els.errorBanner = document.getElementById("errorBanner");
    els.errorMessage = document.getElementById("errorMessage");
    els.outputSurface = document.getElementById("outputSurface");
    els.outputPlaceholder = document.getElementById("outputPlaceholder");
    els.outputLoading = document.getElementById("outputLoading");
    els.translationOutput = document.getElementById("translationOutput");
    els.outputStatus = document.getElementById("outputStatus");
    els.outputStatusText = document.getElementById("outputStatusText");
    els.outputWarning = document.getElementById("outputWarning");
    els.toast = document.getElementById("toast");
  }

  function setOutputStatus(text, active) {
    if (!els.outputStatus || !els.outputStatusText) return;
    els.outputStatusText.textContent = text;
    els.outputStatus.classList.toggle("is-active", Boolean(active));
  }

  function showError(message, markInput = true) {
    if (!els.errorBanner || !els.errorMessage) return;
    els.errorMessage.textContent = message;
    els.errorBanner.hidden = false;
    if (els.sourceText) {
      if (markInput) {
        els.sourceText.setAttribute("aria-invalid", "true");
      } else {
        els.sourceText.removeAttribute("aria-invalid");
      }
    }
  }

  function hideError() {
    if (els.errorBanner) els.errorBanner.hidden = true;
    if (els.errorMessage) els.errorMessage.textContent = "";
    if (els.sourceText) els.sourceText.removeAttribute("aria-invalid");
  }

  function updateCharacterCounter() {
    if (!els.sourceText || !els.charCounter) return;
    const length = els.sourceText.value.length;
    els.charCounter.textContent = `${length} / ${state.maxChars}`;
    els.charCounter.classList.toggle(
      "is-near-limit",
      length >= Math.floor(state.maxChars * 0.9)
    );
  }

  function resetCopyButton() {
    clearTimeout(state.copyResetTimer);
    if (els.copyLabel) els.copyLabel.textContent = "Copy translation";
    if (els.copyButton) els.copyButton.classList.remove("is-copied");
  }

  function resetOutput() {
    state.translation = "";
    if (els.translationOutput) {
      els.translationOutput.textContent = "";
      els.translationOutput.hidden = true;
    }
    if (els.outputSurface) {
      els.outputSurface.classList.remove("has-result", "is-loading");
      els.outputSurface.removeAttribute("aria-busy");
    }
    if (els.outputPlaceholder) els.outputPlaceholder.hidden = false;
    if (els.outputLoading) els.outputLoading.hidden = true;
    if (els.outputWarning) {
      els.outputWarning.hidden = true;
      els.outputWarning.textContent = "";
    }
    if (els.copyButton) els.copyButton.disabled = true;
    resetCopyButton();
    setOutputStatus("Ready", false);
  }

  function setLoading(isLoading) {
    state.loading = Boolean(isLoading);
    if (els.translateButton) {
      els.translateButton.disabled = state.loading;
      els.translateButton.classList.toggle("is-loading", state.loading);
    }
    if (els.translateLabel) {
      els.translateLabel.textContent = state.loading ? "Translating…" : "Translate";
    }

    if (state.loading) {
      state.translation = "";
      hideError();
      if (els.outputSurface) {
        els.outputSurface.classList.remove("has-result");
        els.outputSurface.classList.add("is-loading");
        els.outputSurface.setAttribute("aria-busy", "true");
      }
      if (els.outputPlaceholder) els.outputPlaceholder.hidden = true;
      if (els.translationOutput) {
        els.translationOutput.hidden = true;
        els.translationOutput.textContent = "";
      }
      if (els.outputLoading) els.outputLoading.hidden = false;
      if (els.outputWarning) {
        els.outputWarning.hidden = true;
        els.outputWarning.textContent = "";
      }
      if (els.copyButton) els.copyButton.disabled = true;
      resetCopyButton();
      setOutputStatus("Translating", true);
    } else {
      if (els.outputSurface) {
        els.outputSurface.classList.remove("is-loading");
        els.outputSurface.removeAttribute("aria-busy");
      }
      if (els.outputLoading) els.outputLoading.hidden = true;
    }
  }

  function showResult(payload) {
    const translation = typeof payload.translation === "string" ? payload.translation : "";
    state.translation = translation;

    if (els.outputSurface) {
      els.outputSurface.classList.remove("is-loading");
      els.outputSurface.removeAttribute("aria-busy");
    }
    if (els.outputLoading) els.outputLoading.hidden = true;

    if (translation) {
      if (els.translationOutput) {
        els.translationOutput.textContent = translation;
        els.translationOutput.hidden = false;
      }
      if (els.outputPlaceholder) els.outputPlaceholder.hidden = true;
      if (els.outputSurface) els.outputSurface.classList.add("has-result");
      if (els.copyButton) els.copyButton.disabled = false;
      setOutputStatus("Translated", true);
    } else {
      if (els.translationOutput) {
        els.translationOutput.textContent = "";
        els.translationOutput.hidden = true;
      }
      if (els.outputPlaceholder) els.outputPlaceholder.hidden = false;
      if (els.outputSurface) els.outputSurface.classList.remove("has-result");
      if (els.copyButton) els.copyButton.disabled = true;
      setOutputStatus("No output", false);
    }

    const warnings = Array.isArray(payload.warnings)
      ? payload.warnings.filter((item) => typeof item === "string" && item.trim())
      : [];
    if (warnings.length > 0 && els.outputWarning) {
      els.outputWarning.textContent = warnings.join(" ");
      els.outputWarning.hidden = false;
    } else if (els.outputWarning) {
      els.outputWarning.hidden = true;
      els.outputWarning.textContent = "";
    }
  }

  function validateInput() {
    if (!els.sourceText) return null;
    const raw = els.sourceText.value;
    if (!raw.trim()) {
      showError("Please enter an English sentence to translate.", true);
      els.sourceText.focus();
      return null;
    }
    if (raw.length > state.maxChars) {
      showError(
        `Input is too long. Please keep it under ${state.maxChars} characters.`,
        true
      );
      els.sourceText.focus();
      return null;
    }
    return raw;
  }

  function cancelPendingRequest() {
    if (state.controller) {
      state.controller.abort();
      state.controller = null;
    }
    state.requestId += 1;
    if (state.loading) setLoading(false);
  }

  async function translate() {
    if (state.loading) return;
    hideError();
    const text = validateInput();
    if (text === null) return;

    const controller =
      typeof AbortController !== "undefined" ? new AbortController() : null;
    state.controller = controller;
    state.requestId += 1;
    const requestId = state.requestId;
    setLoading(true);

    try {
      const response = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
        signal: controller ? controller.signal : undefined,
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (parseError) {
        payload = null;
      }

      if (requestId !== state.requestId) return;

      if (!response.ok) {
        const message =
          payload && typeof payload.error === "string" && payload.error.trim()
            ? payload.error
            : "Translation failed. Please try again.";
        throw new Error(message);
      }
      if (!payload || typeof payload !== "object") {
        throw new Error("Unexpected response from the translation service.");
      }

      setLoading(false);
      showResult(payload);
    } catch (error) {
      if (error && error.name === "AbortError") return;
      if (requestId !== state.requestId) return;

      setLoading(false);
      resetOutput();
      const errorName = error && typeof error.name === "string" ? error.name : "";
      let message = error && typeof error.message === "string" ? error.message.trim() : "";
      if (!message || errorName === "TypeError" || errorName === "NetworkError") {
        message =
          "Could not reach the translation service. Please make sure the local server is running and try again.";
      }
      setOutputStatus("Unavailable", false);
      showError(message, true);
    } finally {
      if (state.controller === controller) state.controller = null;
    }
  }

  function clearAll() {
    cancelPendingRequest();
    if (els.sourceText) {
      els.sourceText.value = "";
      els.sourceText.maxLength = state.maxChars;
    }
    hideError();
    updateCharacterCounter();
    resetOutput();
    if (els.sourceText) els.sourceText.focus();
  }

  function showToast(message) {
    if (!els.toast) return;
    els.toast.textContent = message;
    els.toast.classList.add("is-visible");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      els.toast.classList.remove("is-visible");
      els.toast.textContent = "";
    }, 2200);
  }

  function fallbackCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.className = "sr-only";
    document.body.appendChild(area);
    area.select();
    let succeeded = false;
    try {
      succeeded = document.execCommand("copy");
    } finally {
      if (area.parentNode) area.parentNode.removeChild(area);
      else if (typeof area.remove === "function") area.remove();
    }
    if (!succeeded) throw new Error("Copy command was rejected.");
  }

  async function copyTranslation() {
    if (!state.translation) return;
    const text = state.translation;
    let copied = false;

    try {
      if (
        typeof navigator !== "undefined" &&
        navigator.clipboard &&
        typeof navigator.clipboard.writeText === "function" &&
        window.isSecureContext !== false
      ) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch (error) {
      copied = false;
    }

    if (!copied) {
      try {
        fallbackCopy(text);
        copied = true;
      } catch (error) {
        copied = false;
      }
    }

    if (!copied) {
      resetCopyButton();
      showError(
        "Could not copy the translation. Please select and copy the text manually.",
        false
      );
      return;
    }

    if (els.copyLabel) els.copyLabel.textContent = "Copied!";
    if (els.copyButton) els.copyButton.classList.add("is-copied");
    clearTimeout(state.copyResetTimer);
    state.copyResetTimer = setTimeout(() => {
      if (els.copyLabel) els.copyLabel.textContent = "Copy translation";
      if (els.copyButton) els.copyButton.classList.remove("is-copied");
    }, 1800);
    showToast("Urdu translation copied to clipboard.");
  }

  function init() {
    cacheElements();
    if (!els.sourceText) return;

    els.sourceText.maxLength = state.maxChars;
    updateCharacterCounter();
    resetOutput();

    if (els.outputWarning) els.outputWarning.hidden = true;

    els.sourceText.addEventListener("input", () => {
      updateCharacterCounter();
      if (els.errorBanner && !els.errorBanner.hidden) hideError();
    });

    els.sourceText.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        translate();
      }
    });

    if (els.translateButton) els.translateButton.addEventListener("click", translate);
    if (els.clearButton) els.clearButton.addEventListener("click", clearAll);
    if (els.copyButton) els.copyButton.addEventListener("click", copyTranslation);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
