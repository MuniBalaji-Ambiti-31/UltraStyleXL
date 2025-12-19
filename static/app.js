// UltraStyleXL front-end logic

const DEFAULTS = {
    ghibli: {
        strength: 0.67,
        steps: 38,
        guidance: 6.5,
        seed: 42,
    },
    popart: {
        strength: 0.85,
        steps: 48,
        guidance: 8.5,
        seed: 42,
    },
    cyberpunk: {
        strength: 0.82,
        steps: 40,
        guidance: 7.0,
        seed: 42,
    },
};

const imageInput = document.getElementById("image-input");
const styleSelect = document.getElementById("style-select");

const strengthSlider = document.getElementById("strength-slider");
const stepsSlider = document.getElementById("steps-slider");
const guidanceSlider = document.getElementById("guidance-slider");
const seedInput = document.getElementById("seed-input");

const strengthValue = document.getElementById("strength-value");
const stepsValue = document.getElementById("steps-value");
const guidanceValue = document.getElementById("guidance-value");

const generateBtn = document.getElementById("generate-btn");
const statusText = document.getElementById("status-text");
const styleHint = document.getElementById("style-hint");

// Preview images & cards
const previewImages = {
    ghibli: document.getElementById("preview-ghibli"),
    popart: document.getElementById("preview-popart"),
    cyberpunk: document.getElementById("preview-cyberpunk"),
};

const previewCards = {
    ghibli: document.getElementById("card-ghibli"),
    popart: document.getElementById("card-popart"),
    cyberpunk: document.getElementById("card-cyberpunk"),
};

const downloadButtons = document.querySelectorAll(".download-btn");
const generatedURLs = {
    ghibli: null,
    popart: null,
    cyberpunk: null,
};

// ------------------------------------------------------------------
// Helper: update slider labels
// ------------------------------------------------------------------
function updateSliderLabels() {
    strengthValue.textContent = strengthSlider.value;
    stepsValue.textContent = stepsSlider.value;
    guidanceValue.textContent = guidanceSlider.value;
}

// ------------------------------------------------------------------
// Helper: load defaults for current style (single-style mode only)
// ------------------------------------------------------------------
function applyDefaultsForStyle(style) {
    if (style === "all") {
        // In All 3 mode we use locked backend defaults; disable sliders.
        strengthSlider.disabled = true;
        stepsSlider.disabled = true;
        guidanceSlider.disabled = true;
        seedInput.disabled = true;

        styleHint.textContent =
            "In 'All 3 Styles' mode, each style uses its own locked default settings. Sliders are disabled.";
        styleHint.style.color = "#a5b4fc";
        return;
    }

    strengthSlider.disabled = false;
    stepsSlider.disabled = false;
    guidanceSlider.disabled = false;
    seedInput.disabled = false;

    styleHint.textContent =
        "You can tweak these values, but they start at the locked defaults for the selected style.";
    styleHint.style.color = "#9ca3af";

    const cfg = DEFAULTS[style];
    if (!cfg) return;

    strengthSlider.value = cfg.strength;
    stepsSlider.value = cfg.steps;
    guidanceSlider.value = cfg.guidance;
    seedInput.value = cfg.seed;

    updateSliderLabels();
}

// ------------------------------------------------------------------
// Style change listener
// ------------------------------------------------------------------
styleSelect.addEventListener("change", () => {
    applyDefaultsForStyle(styleSelect.value);
});

// Slider label updates
[strengthSlider, stepsSlider, guidanceSlider].forEach((slider) => {
    slider.addEventListener("input", updateSliderLabels);
});

// ------------------------------------------------------------------
// Generate button logic
// ------------------------------------------------------------------
generateBtn.addEventListener("click", async () => {
    const file = imageInput.files[0];
    if (!file) {
        statusText.textContent = "Please upload an input portrait image first.";
        statusText.style.color = "#f97373";
        return;
    }

    const style = styleSelect.value;

    const formData = new FormData();
    formData.append("image", file);
    formData.append("style", style);

    if (style !== "all") {
        // Single-style mode: send current slider values
        formData.append("strength", strengthSlider.value);
        formData.append("steps", stepsSlider.value);
        formData.append("guidance_scale", guidanceSlider.value);
        formData.append("seed", seedInput.value || "42");
    } else {
        // All 3: backend will ignore these, but we send something valid anyway
        formData.append("strength", "0.0");
        formData.append("steps", "0");
        formData.append("guidance_scale", "0.0");
        formData.append("seed", "42");
    }

    statusText.textContent = "Generating... this can take a few seconds.";
    statusText.style.color = "#a5b4fc";
    generateBtn.disabled = true;

    try {
        const resp = await fetch("/api/generate", {
            method: "POST",
            body: formData,
        });

        if (!resp.ok) {
            const errText = await resp.text();
            throw new Error(errText || `HTTP error ${resp.status}`);
        }

        const data = await resp.json();
        const results = data.results || {};

        // Clear previous URLs
        generatedURLs.ghibli = null;
        generatedURLs.popart = null;
        generatedURLs.cyberpunk = null;

        // Hide all images by default
        Object.values(previewImages).forEach((img) => {
            img.style.display = "none";
        });

        // Populate previews
        ["ghibli", "popart", "cyberpunk"].forEach((styleName) => {
            const entry = results[styleName];
            if (!entry) {
                // In single-style mode we keep other cards but empty
                return;
            }

            const url = entry.url || entry; // supports {style: "/outputs/.."} or {style: {url: ".."}}
            generatedURLs[styleName] = url;

            const imgEl = previewImages[styleName];
            imgEl.src = url + `?t=${Date.now()}`; // bust cache
            imgEl.style.display = "block";
        });

        statusText.textContent = "Done! Scroll right to see all outputs.";
        statusText.style.color = "#4ade80";
    } catch (err) {
        console.error(err);
        statusText.textContent = "Generation failed. Check console / backend logs.";
        statusText.style.color = "#f97373";
    } finally {
        generateBtn.disabled = false;
    }
});

// ------------------------------------------------------------------
// Download buttons
// ------------------------------------------------------------------
downloadButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
        const style = btn.dataset.style;
        const url = generatedURLs[style];

        if (!url) {
            statusText.textContent = `No ${style} image generated yet.`;
            statusText.style.color = "#f97373";
            return;
        }

        // Trigger browser download
        const link = document.createElement("a");
        link.href = url;
        link.download = `${style}_ultrastylexl.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
});

// ------------------------------------------------------------------
// Initial setup
// ------------------------------------------------------------------
applyDefaultsForStyle("ghibli");
updateSliderLabels();
