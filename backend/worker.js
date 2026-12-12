
/* ============================================================
   VYREON V0.3 - BACKEND WORKER
   AEQIRO TECHNOLOGIES
   ============================================================ */

const MODEL_VERSION = "0.3.0";
const MAX_PROMPT_LENGTH = 1000;

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Content-Type": "application/json"
};

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: CORS_HEADERS
  });
}

function errorResponse(message, status) {
  return jsonResponse({
    success: false,
    project: "VYREON",
    version: MODEL_VERSION,
    error: message
  }, status);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const path = url.pathname;
    const method = request.method;

    // --------------------------------------------------------
    // CORS PREFLIGHT
    // --------------------------------------------------------

    if (method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: CORS_HEADERS
      });
    }

    // --------------------------------------------------------
    // HEALTH CHECK
    // --------------------------------------------------------

    if (path === "/" && method === "GET") {
      return jsonResponse({
        success: true,
        project: "VYREON",
        company: "AEQIRO Technologies",
        version: MODEL_VERSION,
        status: "Backend online",
        model_connected: false,
        generation_available: false
      });
    }

    // --------------------------------------------------------
    // MODEL INFORMATION
    // --------------------------------------------------------

    if (path === "/api/model" && method === "GET") {
      return jsonResponse({
        name: "VYREON",
        company: "AEQIRO Technologies",
        version: MODEL_VERSION,
        architecture: "DCGAN-style GAN",
        resolution: "32x32",
        output: "RGB",
        latent_dimension: 100,
        text_to_image: false,
        trained: false,
        model_connected: false,
        status: "Research and development"
      });
    }

    // --------------------------------------------------------
    // IMAGE GENERATION
    // --------------------------------------------------------

    if (path === "/api/generate" && method === "POST") {
      let body;

      try {
        body = await request.json();
      } catch {
        return errorResponse("Invalid JSON request.", 400);
      }

      if (
        !body ||
        typeof body.prompt !== "string" ||
        body.prompt.trim().length === 0
      ) {
        return errorResponse("A valid prompt is required.", 400);
      }

      const prompt = body.prompt.trim();

      if (prompt.length > MAX_PROMPT_LENGTH) {
        return errorResponse(
          "Prompt must not exceed 1000 characters.",
          400
        );
      }

      const allowedStyles = [
        "realistic",
        "cinematic",
        "anime",
        "digital",
        "fantasy"
      ];

      const style =
        typeof body.style === "string" &&
        allowedStyles.includes(body.style)
          ? body.style
          : "realistic";

      // Model integration will be implemented later.
      return jsonResponse({
        success: false,
        project: "VYREON",
        version: MODEL_VERSION,
        status: "Model not connected",
        message:
          "The VYREON generation model is still under development.",
        prompt_received: true,
        style_received: style,
        image_generated: false
      }, 503);
    }

    // --------------------------------------------------------
    // METHOD VALIDATION
    // --------------------------------------------------------

    if (
      path === "/" ||
      path === "/api/model" ||
      path === "/api/generate"
    ) {
      return errorResponse("Method not allowed.", 405);
    }

    // --------------------------------------------------------
    // UNKNOWN ROUTE
    // --------------------------------------------------------

    return errorResponse("Endpoint not found.", 404);
  }
};
