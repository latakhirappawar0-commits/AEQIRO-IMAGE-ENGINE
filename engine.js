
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
      <small>VYREON V0.1</small>
    </div>
  </aside>

  <main id="workspace">
    <header id="topbar">
      <div>
        <h3>Creative Workspace</h3>
        <p>Bring your imagination to life.</p>
      </div>
      <span class="status">● ENGINE ONLINE</span>
    </header>

    <section id="creative-studio">
      <div class="welcome">
        <span class="eyebrow">YOUR AI CREATIVE SPACE</span>
        <h1>Create beyond <span>limits.</span></h1>
        <p>Describe your imagination. Let VYREON transform it into art.</p>
      </div>

      <div class="generator">
        <label for="prompt">IMAGE PROMPT</label>
        <textarea id="prompt"
          placeholder="Describe the image you want to create..."></textarea>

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

      <div class="preview">
        <div class="preview-icon">✧</div>
        <h3>Your creation will appear here</h3>
        <p>Enter a prompt to begin your creative journey.</p>
      </div>

      <footer>VYREON IMAGE ENGINE · V0.1 · AEQIRO TECHNOLOGIES</footer>
    </section>
  </main>
`;

document.getElementById("generate").addEventListener("click", () => {
  const prompt = document.getElementById("prompt").value.trim();
  const preview = document.querySelector(".preview");

  if (!prompt) {
    alert("Please enter an image prompt first.");
    return;
  }

  preview.innerHTML = `
    <div class="preview-icon">◈</div>
    <h3>Generation module under development</h3>
    <p>Your prompt has been entered successfully.</p>
    <p class="prompt-display"></p>
  `;

  preview.querySelector(".prompt-display").textContent = prompt;
});

