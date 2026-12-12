
// ============================================================
// VYREON V0.3 - BACKEND WORKER
// AEQIRO TECHNOLOGIES
// ============================================================

const MODEL_VERSION = "0.3.0";

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type"
    }
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // CORS preflight
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: {
          "Access-Control-Allow-Origin": "*",
          "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
          "Access-Control-Allow-Headers": "Content-Type"
        }
      });
    }

    // Health check
    if (url.pathname === "/") {
      return jsonResponse({
        success: true,
        project: "VYREON",
        company: "AEQIRO Technologies",
        version: MODEL_VERSION,
        status: "Backend online",
        model_connected: false
      });
    }

    // Model information
    if (url.pathname === "/api/model" && request.method === "GET") {
      return jsonResponse({
        name: "VYREON",
        version: MODEL_VERSION,
        architecture: "DCGAN-style GAN",
        resolution: "32x32",
        output: "RGB",
        text_to_image: false,
        trained: false,
        status: "Research and development"
      });
    }

    // Image generation endpoint
    if (url.pathname === "/api/generate" && request.method === "POST") {
      let body;

      try {
        body = await request.json();
      } catch {
        return jsonResponse({
          success: false,
          error: "Invalid JSON request."
        }, 400);
      }

      if (
        !body ||
        typeof body.prompt !== "string" ||
        body.prompt.trim().length === 0
      ) {
        return jsonResponse({
          success: false,
          error: "A valid prompt is required."
        }, 400);
      }

      return jsonResponse({
        success: false,
        project: "VYREON",
        version: MODEL_VERSION,
        status: "Model not connected",
        message: "The VYREON generation model is still under development.",
        image_generated: false
      }, 503);
    }

    return jsonResponse({
      success: false,
      error: "Endpoint not found."
    }, 404);
  }
};
