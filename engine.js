
// ============================================================
// VYREON V0.3 - FRONTEND ENGINE
// AEQIRO TECHNOLOGIES
// ============================================================

// Replace this with your deployed Cloudflare Worker URL
// when the backend is deployed.
const API_BASE_URL = "https://YOUR-WORKER-URL.workers.dev";

const app = document.getElementById("app");

if (!app) {
  throw new Error("VYREON application container was not found.");
}

// ------------------------------------------------------------
// APPLICATION INTERFACE
// ------------------------------------------------------------

app.innerHTML = `
  <aside id="sidebar">
    <div class="brand">
      <h2>VYREON</h2>
      <span>AI CREATIVE STUDIO</span>
    </div>

    <nav aria-label="Main navigation">
      <button class="active" data-view="home">⌂ &nbsp; Home</button>
      <button data-view="create">✦ &nbsp; Create Image</button>
      <button data-view="gallery">▧ &nbsp; Gallery</button>
      <button data-view="history">◷ &nbsp; History</button>
      <button data-view="settings">⚙ &nbsp; Settings</button>
    </nav>

    <div class="sidebar-footer">
      <span>BY AEQIRO TECHNOLOGIES</span>
      <small>VYREON V0.3</small>
    </div>
  </aside>

  <main id="workspace">
    <header id="topbar">
      <div>
        <h3 id="page-title">Creative Workspace</h3>
        <p id="page-subtitle">Explore the VYREON image engine.</p>
      </div>

      <span class="status" id="engine-status">
        ● CHECKING ENGINE
      </span>
    </header>

    <section id="creative-studio">

      <div id="creative-view">
        <div class="welcome">
          <span class="eyebrow">YOUR AI CREATIVE SPACE</span>
          <h1>Create beyond <span>limits.</span></h1>
          <p>
            Explore VYREON's image-generation research preview.
          </p>
        </div>

        <div class="generator">
          <label for="prompt">IMAGE PROMPT</label>

          <textarea
            id="prompt"
            maxlength="1000"
            placeholder="Describe the image you want to create..."
          ></textarea>

          <div class="controls">
            <div class="control">
              <label for="style">ART STYLE</label>

              <select id="style">
                <option value="realistic">Photorealistic</option>
                <option value="cinematic">Cinematic</option>
                <option value="anime">Anime</option>
                <option value="digital">Digital Art</option>
                <option value="fantasy">Fantasy</option>
              </select>
            </div>

            <button id="generate" type="button">
              ✦ Generate Image
            </button>
          </div>
        </div>

        <div class="preview" id="preview" aria-live="polite">
          <div class="preview-icon">✧</div>
          <h3>Generation Preview</h3>
          <p>
            The VYREON generation model is currently under development.
          </p>
        </div>
      </div>

      <div id="secondary-view" hidden></div>

      <footer>
        VYREON IMAGE ENGINE · V0.3 · AEQIRO TECHNOLOGIES
      </footer>
    </section>
  </main>
`;

// ------------------------------------------------------------
// ELEMENT REFERENCES
// ------------------------------------------------------------

const statusElement = document.getElementById("engine-status");
const pageTitle = document.getElementById("page-title");
const pageSubtitle = document.getElementById("page-subtitle");

const creativeView = document.getElementById("creative-view");
const secondaryView = document.getElementById("secondary-view");

const promptInput = document.getElementById("prompt");
const styleInput = document.getElementById("style");
const generateButton = document.getElementById("generate");
const preview = document.getElementById("preview");

const navigationButtons = document.querySelectorAll(
  "#sidebar nav button"
);

// ------------------------------------------------------------
// NAVIGATION
// ------------------------------------------------------------

const pageInformation = {
  home: {
    title: "Creative Workspace",
    subtitle: "Explore the VYREON image engine."
  },

  create: {
    title: "Create Image",
    subtitle: "Explore the image-generation research preview."
  },

  gallery: {
    title: "Gallery",
    subtitle: "Your generated images will appear here."
  },

  history: {
    title: "Generation History",
    subtitle: "Review your previous generation activity."
  },

  settings: {
    title: "Settings",
    subtitle: "VYREON engine information."
  }
};

function showView(viewName) {
  const page = pageInformation[viewName];

  if (!page) return;

  pageTitle.textContent = page.title;
  pageSubtitle.textContent = page.subtitle;

  navigationButtons.forEach((button) => {
    const isActive = button.dataset.view === viewName;

    button.classList.toggle("active", isActive);
    button.setAttribute("aria-current", isActive ? "page" : "false");
  });

  if (viewName === "home" || viewName === "create") {
    creativeView.hidden = false;
    secondaryView.hidden = true;

    if (viewName === "create") {
      promptInput.focus();
    }

    return;
  }

  creativeView.hidden = true;
  secondaryView.hidden = false;

  renderSecondaryView(viewName);
}

function renderSecondaryView(viewName) {
  const views = {
    gallery: `
      <div class="welcome">
        <span class="eyebrow">YOUR CREATIONS</span>
        <h1>Image <span>Gallery</span></h1>
        <p>
          No generated images are available yet.
          Gallery support will be added when image generation is connected.
        </p>
      </div>
    `,

    history: `
      <div class="welcome">
        <span class="eyebrow">YOUR ACTIVITY</span>
        <h1>Generation <span>History</span></h1>
        <p>
          No generation history is available yet.
          History support is planned for a future version.
        </p>
      </div>
    `,

    settings: `
      <div class="welcome">
        <span class="eyebrow">ENGINE INFORMATION</span>
        <h1>VYREON <span>Settings</span></h1>
        <p>Version: 0.3.0</p>
        <p>Architecture: DCGAN-style GAN</p>
        <p>Output resolution: 32 × 32 RGB</p>
        <p>Text-to-image: Not implemented</p>
        <p>Model connection: Under development</p>
        <p>Company: AEQIRO Technologies</p>
      </div>
    `
  };

  secondaryView.innerHTML = views[viewName] || "";
}

navigationButtons.forEach((button) => {
  button.addEventListener("click", () => {
    showView(button.dataset.view);
  });
});

// ------------------------------------------------------------
// ENGINE STATUS
// ------------------------------------------------------------

function setEngineStatus(message) {
  statusElement.textContent = message;
}

async function checkEngine() {
  if (API_BASE_URL.includes("YOUR-WORKER-URL")) {
    setEngineStatus("● API NOT CONFIGURED");
    return;
  }

  try {
    const response = await fetch(API_BASE_URL, {
      method: "GET"
    });

    if (!response.ok) {
      throw new Error("Backend unavailable.");
    }

    const data = await response.json();

    if (data.model_connected) {
      setEngineStatus("● MODEL CONNECTED");
    } else {
      setEngineStatus("● BACKEND ONLINE · MODEL UNDER DEVELOPMENT");
    }

  } catch (error) {
    setEngineStatus("● BACKEND OFFLINE");
  }
}

// ------------------------------------------------------------
// PREVIEW HELPERS
// ------------------------------------------------------------

function showPreview(title, message, isError = false) {
  preview.replaceChildren();

  const icon = document.createElement("div");
  icon.className = "preview-icon";
  icon.textContent = isError ? "◈" : "✧";

  const heading = document.createElement("h3");
  heading.textContent = title;

  const description = document.createElement("p");
  description.textContent = message;

  if (isError) {
    description.classList.add("error-message");
  }

  preview.append(icon, heading, description);
}

// ------------------------------------------------------------
// IMAGE GENERATION REQUEST
// ------------------------------------------------------------

async function generateImage() {
  const prompt = promptInput.value.trim();
  const style = styleInput.value;

  if (!prompt) {
    showPreview(
      "Prompt required",
      "Please enter a description before continuing.",
      true
    );

    promptInput.focus();
    return;
  }

  if (API_BASE_URL.includes("YOUR-WORKER-URL")) {
    showPreview(
      "API not configured",
      "The backend URL has not been configured yet.",
      true
    );

    return;
  }

  generateButton.disabled = true;
  generateButton.textContent = "Processing...";

  showPreview(
    "Connecting to VYREON...",
    "Checking the generation service."
  );

  try {
    const response = await fetch(
      API_BASE_URL + "/api/generate",
      {
        method: "POST",

        headers: {
          "Content-Type": "application/json"
        },

        body: JSON.stringify({
          prompt,
          style
        })
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.message ||
        data.error ||
        "Generation service unavailable."
      );
    }

    if (data.image_url) {
      const image = document.createElement("img");

      image.src = data.image_url;
      image.alt = "VYREON generated image";
      image.style.maxWidth = "100%";
      image.style.borderRadius = "12px";

      preview.replaceChildren(image);
    } else {
      showPreview(
        "Request received",
        "The backend accepted the request, but no image was returned."
      );
    }

  } catch (error) {
    showPreview(
      "Generation unavailable",
      error.message || "Unable to contact the generation service.",
      true
    );

  } finally {
    generateButton.disabled = false;
    generateButton.textContent = "✦ Generate Image";
  }
}

// ------------------------------------------------------------
// EVENT LISTENERS
// ------------------------------------------------------------

generateButton.addEventListener("click", generateImage);

promptInput.addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    (event.ctrlKey || event.metaKey)
  ) {
    generateImage();
  }
});

// ------------------------------------------------------------
// INITIALIZATION
// ------------------------------------------------------------

showView("home");
checkEngine();

console.log("VYREON V0.3 frontend initialized.");
