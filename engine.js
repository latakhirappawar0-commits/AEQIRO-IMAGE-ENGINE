
// ============================================================
// VYREON V0.3 - FRONTEND ENGINE
// AEQIRO TECHNOLOGIES
// ============================================================

// IMPORTANT:
// Replace this with your deployed Cloudflare Worker URL.
const API_BASE_URL = "https://YOUR-WORKER-URL.workers.dev";

const app = document.getElementById("app");

app.innerHTML = `
  <aside id="sidebar">
    <div class="brand">
      <h2>VYREON</h2>
      <span>AI CREATIVE STUDIO</span>
    </div>

    <nav>
      <button class="active">⌂ &nbsp; Home</button>
      <button>✦ &nbsp; Create Image</button>
      <button>▧ &nbsp; Gallery</button>
      <button>◷ &nbsp; History</button>
      <button>⚙ &nbsp; Settings</button>
    </nav>

    <div class="sidebar-footer">
      <span>BY AEQIRO TECHNOLOGIES</span>
      <small>VYREON V0.3</small>
    </div>
  </aside>

  <main id="workspace">
    <header id="topbar">
      <div>
        <h3>Creative Workspace</h3>
        <p>Bring your imagination to life.</p>
      </div>
      <span class="status" id="engine-status">● CHECKING ENGINE</span>
    </header>

    <section id="creative-studio">
      <div class="welcome">
        <span class="eyebrow">YOUR AI CREATIVE SPACE</span>
        <h1>Create beyond <span>limits.</span></h1>
        <p>Describe your imagination. Let VYREON transform it into art.</p>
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

          <button id="generate">✦ Generate Image</button>
        </div>
      </div>

      <div class="preview" id="preview" aria-live="polite">
        <div class="preview-icon">✧</div>
        <h3>Your creation will appear here</h3>
        <p>Enter a prompt to begin your creative journey.</p>
      </div>

      <footer>VYREON IMAGE ENGINE · V0.3 · AEQIRO TECHNOLOGIES</footer>
    </section>
  </main>
`;

// ------------------------------------------------------------
// ENGINE STATUS
// ------------------------------------------------------------

async function checkEngine() {
  const status = document.getElementById("engine-status");

  try {
    const response = await fetch(API_BASE_URL);

    if (!response.ok) {
      throw new Error("Backend unavailable");
    }

    const data = await response.json();

    status.textContent = data.model_connected
      ? "● MODEL CONNECTED"
      : "● BACKEND ONLINE · MODEL UNDER DEVELOPMENT";

  } catch (error) {
    status.textContent = "● BACKEND OFFLINE";
  }
}

// ------------------------------------------------------------
// GENERATION REQUEST
// ------------------------------------------------------------

async function generateImage() {
  const prompt = document.getElementById("prompt").value.trim();
  const style = document.getElementById("style").value;

  const preview = document.getElementById("preview");
  const button = document.getElementById("generate");

  if (!prompt) {
    alert("Please enter an image prompt first.");
    return;
  }

  button.disabled = true;
  button.textContent = "Processing...";

  preview.innerHTML = `
    <div class="preview-icon">◈</div>
    <h3>Connecting to VYREON...</h3>
    <p>Checking generation service.</p>
  `;

  try {
    const response = await fetch(
      API_BASE_URL + "/api/generate",
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          prompt: prompt,
          style: style
        })
      }
    );

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.message || data.error || "Generation service unavailable."
      );
    }

    preview.innerHTML = `
      <div class="preview-icon">✧</div>
      <h3>Request received</h3>
      <p>VYREON has received your request.</p>
    `;

  } catch (error) {
    preview.innerHTML = `
      <div class="preview-icon">◈</div>
      <h3>Generation unavailable</h3>
      <p class="error-message"></p>
      <p>Your prompt has not been converted into an image.</p>
    `;

    preview.querySelector(".error-message").textContent =
      error.message;

  } finally {
    button.disabled = false;
    button.textContent = "✦ Generate Image";
  }
}

// ------------------------------------------------------------
// EVENT LISTENERS
// ------------------------------------------------------------

document
  .getElementById("generate")
  .addEventListener("click", generateImage);

// Start backend status check.
checkEngine();

console.log("VYREON V0.3 frontend initialized.");
