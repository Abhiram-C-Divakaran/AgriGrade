import express from "express";
import path from "path";
import multer from "multer";
import { createServer as createViteServer } from "vite";
import cors from "cors";
import dotenv from "dotenv";
import { GoogleGenAI, HarmBlockThreshold, HarmCategory } from "@google/genai";

dotenv.config();

const PLACEHOLDER_KEYS = new Set([
  "",
  "your_gemini_api_key",
  "your_groq_api_key",
  "your_key_here",
  "replace_me",
]);

function readConfiguredKey(envVarName: string): string | null {
  const raw = process.env[envVarName]?.trim() || "";
  if (PLACEHOLDER_KEYS.has(raw.toLowerCase())) {
    return null;
  }
  return raw;
}

const GEMINI_API_KEY = readConfiguredKey("GEMINI_API_KEY");
const GEMINI_MODEL = (process.env.GEMINI_MODEL || "gemini-2.5-flash").trim();
const GEMINI_API_BASE_URL = (process.env.GEMINI_API_BASE_URL || "").trim();
const ai = GEMINI_API_KEY
  ? new GoogleGenAI({
    apiKey: GEMINI_API_KEY,
    ...(GEMINI_API_BASE_URL ? { httpOptions: { baseUrl: GEMINI_API_BASE_URL } } : {}),
  })
  : null;

const GROQ_API_KEY = readConfiguredKey("GROQ_API_KEY");
const GROQ_MODEL = (process.env.GROQ_MODEL || "qwen/qwen3.8-27b").trim();
const GROQ_API_BASE_URL = (process.env.GROQ_API_BASE_URL || "https://api.groq.com/openai/v1")
  .trim()
  .replace(/\/$/, "");

const ANALYSIS_PROVIDER = (process.env.ANALYSIS_PROVIDER || "gemini").trim().toLowerCase();
const ML_API_URL = (process.env.ML_API_URL || "http://localhost:8000").replace(/\/$/, "");
const ML_FALLBACK_TO_GEMINI =
  (process.env.ML_FALLBACK_TO_GEMINI || "false").trim().toLowerCase() === "true";

const ML_FALLBACK_ELIGIBLE_CODES = new Set([
  "ML_SERVICE_UNAVAILABLE",
  "ML_MODELS_MISSING",
  "UNSUPPORTED_PRODUCE",
  "ANALYSIS_TIMEOUT",
]);

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const GEMINI_TIMEOUT_MS = 45_000;
const GROQ_TIMEOUT_MS = 45_000;
const ML_HEALTH_TIMEOUT_MS = 5_000;
const ML_ANALYZE_TIMEOUT_MS = 60_000;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_UPLOAD_BYTES,
    files: 1,
  },
});

const VALID_MIME_TYPES = new Set(["image/jpeg", "image/jpg", "image/png", "image/webp"]);
const ALLOWED_PRODUCE_TYPES = new Set([
  "apple",
  "banana",
  "mango",
  "tomato",
  "orange",
  "potato",
  "onion",
  "guava",
  "pomegranate",
  "capsicum",
  "other",
]);

const GRADE_MAP: Record<string, AnalysisResult["grade"]> = {
  a: "A",
  "grade a": "A",
  b: "B",
  "grade b": "B",
  c: "C",
  "grade c": "C",
  d: "D",
  "grade d": "D",
  reject: "Reject",
  rejected: "Reject",
};

const VALID_SEVERITIES = new Set(["low", "medium", "high"]);
const RIPENESS_MAP: Record<string, string> = {
  unripe: "Unripe",
  "nearly ripe": "Nearly Ripe",
  nearly_ripe: "Nearly Ripe",
  ripe: "Ripe",
  overripe: "Overripe",
  decayed: "Decayed",
  rotten: "Decayed",
  fresh: "Fresh",
};

type Severity = "low" | "medium" | "high";

type DefectResult = {
  type: string;
  confidence: number;
  severity: Severity;
  affected_area_percent: number;
  bbox?: [number, number, number, number];
  mask_polygon?: [number, number][];
};

type ModelVersionInfo = {
  freshness?: string;
  defects?: string;
};

type AnalysisProviderName = "gemini" | "groq" | "ml";

type AnalysisResult = {
  success: true;
  ai_available: true;
  provider: AnalysisProviderName;
  model: string;
  produce: string;
  quality_score: number;
  grade: "A" | "B" | "C" | "D" | "Reject";
  ripeness: {
    stage: string;
    confidence: number;
  };
  defects: DefectResult[];
  total_defect_area_percent: number;
  recommendation: string;
  model_confidence: number;
  explanation: string;
  model_version?: ModelVersionInfo;
  apple_mask_polygon?: [number, number][];
  fallback_used?: boolean;
  fallback_reason?: string;
};

class ServiceError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function sendError(res: express.Response, status: number, code: string, message: string) {
  return res.status(status).json({
    success: false,
    error: code,
    message,
    details: message,
  });
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function hasValidImageSignature(buffer: Buffer): boolean {
  if (buffer.length < 12) return false;

  // JPEG: FF D8 FF
  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return true;
  }

  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    return true;
  }

  // WEBP: "RIFF" .... "WEBP"
  if (
    buffer.subarray(0, 4).toString("ascii") === "RIFF" &&
    buffer.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    return true;
  }

  return false;
}

function requireString(value: unknown, field: string): string {
  if (typeof value !== "string" || !value.trim()) {
    throw new Error(`Invalid model response: ${field} must be a non-empty string.`);
  }
  return value.trim();
}

function requireNumber(value: unknown, field: string, min: number, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < min || value > max) {
    throw new Error(`Invalid model response: ${field} must be a number between ${min} and ${max}.`);
  }
  return value;
}

function gradeFromScore(score: number): AnalysisResult["grade"] {
  if (score >= 90) return "A";
  if (score >= 75) return "B";
  if (score >= 55) return "C";
  if (score >= 30) return "D";
  return "Reject";
}

function normalizeRipenessStage(value: unknown): string {
  const stage = requireString(value, "ripeness.stage");
  const normalized = RIPENESS_MAP[stage.toLowerCase()];
  if (!normalized) {
    throw new Error("Invalid model response: ripeness.stage is not recognized.");
  }
  return normalized;
}

function parseNormalizedPolygon(raw: unknown, field: string): [number, number][] | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (!Array.isArray(raw) || raw.length < 3) {
    throw new Error(`Invalid model response: ${field} must contain at least three [x, y] points.`);
  }
  const points: [number, number][] = raw.map((pt, idx) => {
    if (!Array.isArray(pt) || pt.length !== 2) {
      throw new Error(`Invalid model response: ${field}[${idx}] must be an [x, y] pair.`);
    }
    const [x, y] = pt;
    if (typeof x !== "number" || !Number.isFinite(x) || typeof y !== "number" || !Number.isFinite(y)) {
      throw new Error(`Invalid model response: ${field}[${idx}] must contain finite numeric coordinates.`);
    }
    return [Math.max(0, Math.min(1000, x)), Math.max(0, Math.min(1000, y))];
  });
  return points;
}

function validateModelResult(
  raw: unknown,
  meta: { provider: AnalysisProviderName; model: string; fallbackProduce: string },
): AnalysisResult {
  if (!isRecord(raw)) {
    throw new Error("Invalid model response: expected a JSON object.");
  }

  const produce =
    typeof raw.produce === "string" && raw.produce.trim()
      ? raw.produce.trim()
      : meta.fallbackProduce;
  let qualityScore = Math.round(requireNumber(raw.quality_score, "quality_score", 0, 100));

  const rawGrade = requireString(raw.grade, "grade").toLowerCase();
  if (!GRADE_MAP[rawGrade]) {
    throw new Error("Invalid model response: grade is not recognized.");
  }

  if (!isRecord(raw.ripeness)) {
    throw new Error("Invalid model response: ripeness is missing.");
  }

  const ripenessStage = normalizeRipenessStage(raw.ripeness.stage);
  const ripenessConfidence = requireNumber(raw.ripeness.confidence, "ripeness.confidence", 0, 1);

  if (!Array.isArray(raw.defects)) {
    throw new Error("Invalid model response: defects must be an array.");
  }

  const defects: DefectResult[] = raw.defects.map((item, index) => {
    if (!isRecord(item)) {
      throw new Error(`Invalid model response: defects[${index}] must be an object.`);
    }

    const type = requireString(item.type, `defects[${index}].type`);
    const confidence = requireNumber(item.confidence, `defects[${index}].confidence`, 0, 1);
    const severity = requireString(item.severity, `defects[${index}].severity`).toLowerCase();

    if (!VALID_SEVERITIES.has(severity)) {
      throw new Error(`Invalid model response: defects[${index}].severity is not recognized.`);
    }

    const affectedAreaPercent = requireNumber(
      item.affected_area_percent,
      `defects[${index}].affected_area_percent`,
      0,
      100,
    );

    let bbox: [number, number, number, number] | undefined;
    if (item.bbox !== undefined && item.bbox !== null) {
      if (!Array.isArray(item.bbox) || item.bbox.length !== 4) {
        throw new Error(`Invalid model response: defects[${index}].bbox must contain four coordinates.`);
      }

      const coordinates = item.bbox.map((value, coordinateIndex) => {
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new Error(`Invalid model response: defects[${index}].bbox[${coordinateIndex}] must be numeric.`);
        }
        return Math.max(0, Math.min(1000, value));
      });
      bbox = coordinates as [number, number, number, number];
    }

    const maskPolygon = parseNormalizedPolygon(item.mask_polygon, `defects[${index}].mask_polygon`);

    return {
      type,
      confidence,
      severity: severity as Severity,
      affected_area_percent: affectedAreaPercent,
      ...(bbox ? { bbox } : {}),
      ...(maskPolygon ? { mask_polygon: maskPolygon } : {}),
    };
  });

  const totalDefectAreaPercent = requireNumber(
    raw.total_defect_area_percent,
    "total_defect_area_percent",
    0,
    100,
  );

  const recommendation = requireString(raw.recommendation, "recommendation");
  const modelConfidence = requireNumber(raw.model_confidence, "model_confidence", 0, 1);
  const explanation = requireString(raw.explanation, "explanation");

  const severeDefect = defects.some((defect) => defect.severity === "high");
  const severeRotOrMold = defects.some((defect) => {
    const type = defect.type.toLowerCase();
    return (
      (type.includes("rot") || type.includes("mold") || type.includes("decay")) &&
      (defect.severity === "high" || defect.affected_area_percent >= 10)
    );
  });

  if (severeRotOrMold || totalDefectAreaPercent > 20 || ripenessStage === "Decayed") {
    qualityScore = Math.min(qualityScore, 29);
  } else if (severeDefect) {
    qualityScore = Math.min(qualityScore, 54);
  }

  let modelVersion: ModelVersionInfo | undefined;
  if (isRecord(raw.model_version)) {
    const freshness = typeof raw.model_version.freshness === "string" ? raw.model_version.freshness : undefined;
    const defectVer = typeof raw.model_version.defects === "string" ? raw.model_version.defects : undefined;
    if (freshness || defectVer) {
      modelVersion = {
        ...(freshness ? { freshness } : {}),
        ...(defectVer ? { defects: defectVer } : {}),
      };
    }
  }

  const appleMaskPolygon = parseNormalizedPolygon(raw.apple_mask_polygon, "apple_mask_polygon");

  return {
    success: true,
    ai_available: true,
    provider: meta.provider,
    model: meta.model,
    produce,
    quality_score: qualityScore,
    grade: gradeFromScore(qualityScore),
    ripeness: {
      stage: ripenessStage,
      confidence: ripenessConfidence,
    },
    defects,
    total_defect_area_percent: totalDefectAreaPercent,
    recommendation,
    model_confidence: modelConfidence,
    explanation,
    ...(modelVersion ? { model_version: modelVersion } : {}),
    ...(appleMaskPolygon ? { apple_mask_polygon: appleMaskPolygon } : {}),
  };
}

function isTimeoutError(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const err = error as { name?: string; code?: string; message?: string };
  return (
    err.name === "TimeoutError" ||
    err.name === "AbortError" ||
    err.code === "ETIMEDOUT" ||
    Boolean(err.message && err.message.toLowerCase().includes("timed out"))
  );
}

function withTimeout<T>(promise: Promise<T>, timeoutMs: number, timeoutMessage: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new ServiceError(504, "ANALYSIS_TIMEOUT", timeoutMessage));
    }, timeoutMs);

    promise
      .then((value) => {
        clearTimeout(timer);
        resolve(value);
      })
      .catch((error) => {
        clearTimeout(timer);
        reject(error);
      });
  });
}

function parseJsonResponseText(responseText: string): unknown {
  const withoutThinking = responseText.replace(/<think>[\s\S]*?<\/think>/gi, "");
  const cleaned = withoutThinking.replace(/```json\s*/gi, "").replace(/```/g, "").trim();
  try {
    return JSON.parse(cleaned);
  } catch {
    const firstBrace = cleaned.indexOf("{");
    const lastBrace = cleaned.lastIndexOf("}");
    if (firstBrace !== -1 && lastBrace > firstBrace) {
      return JSON.parse(cleaned.slice(firstBrace, lastBrace + 1));
    }
    throw new Error("Malformed JSON");
  }
}

function mapGeminiError(error: unknown): ServiceError {
  if (error instanceof ServiceError) {
    return error;
  }

  if (isTimeoutError(error)) {
    return new ServiceError(
      504,
      "ANALYSIS_TIMEOUT",
      "Gemini analysis timed out. Please retry with a clearer or smaller image.",
    );
  }

  const errObj = (error && typeof error === "object" ? error : {}) as {
    status?: number;
    code?: string | number;
    message?: string;
  };
  const msg = String(errObj.message || "").toLowerCase();
  const status = typeof errObj.status === "number" ? errObj.status : 0;

  if (
    status === 401 ||
    status === 403 ||
    msg.includes("api_key_invalid") ||
    msg.includes("api key not valid") ||
    msg.includes("permission_denied") ||
    msg.includes("unauthenticated")
  ) {
    return new ServiceError(
      503,
      "AI_AUTH_ERROR",
      "Gemini API authentication failed. Please check GEMINI_API_KEY in the server configuration.",
    );
  }

  if (
    status === 429 ||
    msg.includes("resource_exhausted") ||
    msg.includes("quota") ||
    msg.includes("rate limit")
  ) {
    return new ServiceError(
      429,
      "RATE_LIMITED",
      "Gemini API rate limit or quota was exceeded. Please wait a moment and try again.",
    );
  }

  if (
    msg.includes("fetch failed") ||
    msg.includes("enotfound") ||
    msg.includes("econnrefused") ||
    msg.includes("econnreset") ||
    msg.includes("network")
  ) {
    return new ServiceError(
      503,
      "AI_SERVICE_UNAVAILABLE",
      "Unable to reach the Gemini API service. Check server internet connectivity and try again.",
    );
  }

  return new ServiceError(
    500,
    "ANALYSIS_ERROR",
    "The grading service encountered an unexpected error while analyzing this image. Please try again.",
  );
}

type MlHealthCheck = {
  ready: boolean;
  reachable: boolean;
  code:
  | "READY"
  | "ML_SERVICE_UNAVAILABLE"
  | "ML_MODELS_MISSING"
  | "ML_DEPENDENCIES_MISSING"
  | "ML_PARTIALLY_LOADED";
  message: string;
  supportedProduce: string[];
  details: unknown;
};

async function getMlHealth(): Promise<MlHealthCheck> {
  try {
    const response = await fetch(`${ML_API_URL}/health`, {
      signal: AbortSignal.timeout(ML_HEALTH_TIMEOUT_MS),
    });
    const text = await response.text();
    let details: unknown = null;
    try {
      details = JSON.parse(text);
    } catch {
      return {
        ready: false,
        reachable: true,
        code: "ML_SERVICE_UNAVAILABLE",
        message: "Python ML service returned an invalid health response.",
        supportedProduce: ["apple"],
        details: null,
      };
    }

    const supportedProduce =
      isRecord(details) && Array.isArray(details.supported_produce)
        ? details.supported_produce.filter((item): item is string => typeof item === "string")
        : ["apple"];

    const ready = response.ok && isRecord(details) && details.ai_ready === true;
    if (ready) {
      return {
        ready: true,
        reachable: true,
        code: "READY",
        message: "Trained Apple ML service is ready.",
        supportedProduce,
        details,
      };
    }

    const upstreamMessage =
      isRecord(details) && typeof details.message === "string" && details.message.trim()
        ? details.message.trim()
        : "ML model weights are not installed or failed to load.";

    let code: MlHealthCheck["code"] = "ML_MODELS_MISSING";
    if (isRecord(details) && isRecord(details.models)) {
      const modelsInfo = details.models;
      const missingFiles = Array.isArray(modelsInfo.missing_files) ? modelsInfo.missing_files : [];
      const missingDeps = Array.isArray(modelsInfo.missing_dependencies)
        ? modelsInfo.missing_dependencies
        : [];
      const freshnessLoaded = modelsInfo.freshness_model_loaded === true || modelsInfo.freshness_model === true;
      const defectLoaded = modelsInfo.defect_model_loaded === true || modelsInfo.defect_model === true;

      if (freshnessLoaded !== defectLoaded) {
        code = "ML_PARTIALLY_LOADED";
      } else if (missingFiles.length > 0) {
        code = "ML_MODELS_MISSING";
      } else if (missingDeps.length > 0) {
        code = "ML_DEPENDENCIES_MISSING";
      }
    }

    return {
      ready: false,
      reachable: true,
      code,
      message: upstreamMessage,
      supportedProduce,
      details,
    };
  } catch (error: unknown) {
    return {
      ready: false,
      reachable: false,
      code: "ML_SERVICE_UNAVAILABLE",
      message: isTimeoutError(error)
        ? "Python ML service health check timed out."
        : "Python ML service is unreachable. Start the FastAPI server on the configured ML_API_URL.",
      supportedProduce: ["apple"],
      details: null,
    };
  }
}

async function analyzeWithMl(file: Express.Multer.File, produceType: string): Promise<AnalysisResult> {
  const formData = new FormData();
  const normalizedMime = file.mimetype.toLowerCase() === "image/jpg" ? "image/jpeg" : file.mimetype.toLowerCase();
  formData.append(
    "image",
    new Blob([new Uint8Array(file.buffer)], { type: normalizedMime }),
    file.originalname || "produce-image.jpg",
  );
  formData.append("produce_type", produceType);

  let response: Response;
  try {
    response = await fetch(`${ML_API_URL}/api/analyze`, {
      method: "POST",
      body: formData,
      signal: AbortSignal.timeout(ML_ANALYZE_TIMEOUT_MS),
    });
  } catch (error: unknown) {
    if (isTimeoutError(error)) {
      throw new ServiceError(
        504,
        "ANALYSIS_TIMEOUT",
        "The Python ML service timed out while analyzing this image. Please try again.",
      );
    }
    throw new ServiceError(
      503,
      "ML_SERVICE_UNAVAILABLE",
      "The Python ML service is unavailable. Make sure the FastAPI service is running and try again.",
    );
  }

  const text = await response.text();
  let parsed: unknown;

  try {
    parsed = JSON.parse(text);
  } catch {
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "The Python ML service returned an invalid response. Please try again.",
    );
  }

  if (!response.ok) {
    const upstreamDetail =
      isRecord(parsed) && typeof parsed.detail === "string" && parsed.detail.trim()
        ? parsed.detail.trim()
        : null;

    if (response.status === 400) {
      throw new ServiceError(400, "INVALID_IMAGE", upstreamDetail || "The uploaded image could not be processed.");
    }
    if (response.status === 413) {
      throw new ServiceError(413, "IMAGE_TOO_LARGE", upstreamDetail || "Image exceeds the 10 MB size limit.");
    }
    if (response.status === 415) {
      throw new ServiceError(
        415,
        "UNSUPPORTED_FORMAT",
        upstreamDetail || "Unsupported image format. Use JPG, PNG, or WEBP.",
      );
    }
    if (response.status === 422) {
      const isUnsupportedProduce = Boolean(
        upstreamDetail && upstreamDetail.toLowerCase().includes("supports apple only"),
      );
      throw new ServiceError(
        422,
        isUnsupportedProduce ? "UNSUPPORTED_PRODUCE" : "PRODUCE_NOT_DETECTED",
        upstreamDetail || "The ML pipeline could not process this produce image.",
      );
    }
    if (response.status === 502) {
      throw new ServiceError(
        502,
        "INVALID_ML_OUTPUT",
        upstreamDetail || "The Python ML model returned an invalid inference output.",
      );
    }
    if (response.status === 503) {
      throw new ServiceError(
        503,
        "ML_MODELS_MISSING",
        upstreamDetail || "ML model weights are missing or not loaded.",
      );
    }

    throw new ServiceError(
      502,
      "ML_ANALYSIS_FAILED",
      "The Python ML service encountered an error while analyzing this image.",
    );
  }

  try {
    return validateModelResult(parsed, {
      provider: "ml",
      model: "EfficientNet-B0 + YOLO11",
      fallbackProduce: produceType,
    });
  } catch (validationError: unknown) {
    console.error("Invalid ML response shape:", validationError);
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "The Python ML service returned an incomplete or invalid grading payload.",
    );
  }
}

function buildVisionPrompt(produceType: string): string {
  return `
Analyze this image of a ${produceType} for quality grading.
Focus strictly on identifying defects like rot, mold, bruises, dark spots, cuts, cracks, skin discoloration, pest damage, deformation, and ripeness.
CRITICAL INSTRUCTION: If you see rot, mold, or severe decay, the quality score MUST be low (e.g., < 50) and the grade MUST be D or Reject. A rotten apple should NEVER get an A or B score. Penalize heavily for structural breakdown.
Do NOT classify every tiny dark region as a bruise, but DO penalize actual rot heavily.

Return a structured JSON output exactly matching the following schema.
Do NOT output any markdown blocks or backticks, just the raw JSON.

{
  "success": true,
  "ai_available": true,
  "produce": "string",
  "quality_score": number (0-100),
  "grade": "string" (A, B, C, D, or Reject),
  "ripeness": {
    "stage": "string" (Unripe, Nearly Ripe, Ripe, Overripe, Decayed),
    "confidence": number (0.0 to 1.0)
  },
  "defects": [
    {
      "type": "string" (e.g., rot, mold, bruise, dark spot, cut, crack, discoloration, pest damage),
      "confidence": number (0.0 to 1.0),
      "severity": "string" (low, medium, high),
      "affected_area_percent": number,
      "bbox": [x1, y1, x2, y2] (coordinates out of 1000 for width/height relative percentages, or estimate)
    }
  ],
  "total_defect_area_percent": number,
  "recommendation": "string",
  "model_confidence": number (0.0 to 1.0),
  "explanation": "string"
}

Scoring guide:
Start at 100.
Minor cosmetic spot: -1 to -3
Minor bruise: -3 to -8
Moderate bruising: -8 to -15
Discoloration: -5 to -15
Crack/cut: -5 to -20
Pest damage: -10 to -25
Rot: -20 to -60
Mold: -25 to -70
If extensive rot/mold is detected, cap score at <= 29.

Grades:
A = 90-100
B = 75-89
C = 55-74
D = 30-54
Reject = 0-29

Make sure total_defect_area_percent reflects reality based on the image.
`;
}

async function analyzeWithGroq(
  file: Express.Multer.File,
  produceType: string,
  normalizedMimeType: string,
): Promise<AnalysisResult> {
  if (!GROQ_API_KEY) {
    throw new ServiceError(
      503,
      "AI_NOT_CONFIGURED",
      "GROQ_API_KEY is missing. Add a valid key to .env and restart the server.",
    );
  }

  const base64Data = file.buffer.toString("base64");
  const groqMimeType = normalizedMimeType === "image/jpg" ? "image/jpeg" : normalizedMimeType;
  const prompt = buildVisionPrompt(produceType);

  let response: Response;
  try {
    response = await fetch(`${GROQ_API_BASE_URL}/chat/completions`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: GROQ_MODEL,
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: prompt },
              {
                type: "image_url",
                image_url: {
                  url: `data:${groqMimeType};base64,${base64Data}`,
                },
              },
            ],
          },
        ],
        temperature: 0.1,
        max_completion_tokens: 1024,
        response_format: { type: "json_object" },
      }),
      signal: AbortSignal.timeout(GROQ_TIMEOUT_MS),
    });
  } catch (error: unknown) {
    if (isTimeoutError(error)) {
      throw new ServiceError(
        504,
        "ANALYSIS_TIMEOUT",
        "Groq analysis timed out. Please retry with a clearer or smaller image.",
      );
    }
    throw new ServiceError(
      503,
      "AI_SERVICE_UNAVAILABLE",
      "Unable to reach the Groq API service. Check server internet connectivity and try again.",
    );
  }

  const rawText = await response.text();
  let payload: unknown = null;
  try {
    payload = JSON.parse(rawText);
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const upstreamMsg =
      isRecord(payload) && isRecord(payload.error) && typeof payload.error.message === "string"
        ? payload.error.message
        : "";
    console.error("Groq API error:", {
      status: response.status,
      model: GROQ_MODEL,
      message: upstreamMsg.slice(0, 200),
    });

    if (response.status === 401 || response.status === 403) {
      throw new ServiceError(
        503,
        "AI_AUTH_ERROR",
        "Groq API authentication failed. Please check GROQ_API_KEY in the server configuration.",
      );
    }
    if (response.status === 429) {
      throw new ServiceError(
        429,
        "RATE_LIMITED",
        "Groq API rate limit or quota was exceeded. Please wait a moment and try again.",
      );
    }
    if (
      response.status === 413 ||
      upstreamMsg.toLowerCase().includes("too large") ||
      upstreamMsg.toLowerCase().includes("4mb")
    ) {
      throw new ServiceError(
        413,
        "IMAGE_TOO_LARGE",
        "Image payload exceeds Groq Vision's size limit (~4 MB base64). Please upload a smaller or compressed image.",
      );
    }
    if (response.status === 400 || response.status === 404) {
      throw new ServiceError(
        502,
        "AI_MODEL_ERROR",
        `Groq Vision request failed for model "${GROQ_MODEL}". Check GROQ_MODEL and image format, then retry.`,
      );
    }
    throw new ServiceError(
      502,
      "AI_SERVICE_UNAVAILABLE",
      "The Groq Vision service returned an upstream error. Please try again.",
    );
  }

  const choices = isRecord(payload) && Array.isArray(payload.choices) ? payload.choices : [];
  const firstChoice = choices[0];
  const message = isRecord(firstChoice) && isRecord(firstChoice.message) ? firstChoice.message : null;
  const content = message?.content;

  let responseText = "";
  if (typeof content === "string") {
    responseText = content;
  } else if (Array.isArray(content)) {
    responseText = content
      .map((part) => (isRecord(part) && typeof part.text === "string" ? part.text : ""))
      .join("\n");
  }

  if (!responseText.trim()) {
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Groq returned an empty response. Please retry with a clearer photo.",
    );
  }

  let parsed: unknown;
  try {
    parsed = parseJsonResponseText(responseText);
  } catch {
    console.error("Failed to parse Groq JSON:", responseText.substring(0, 500));
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Groq returned a malformed response. Please retry the analysis.",
    );
  }

  try {
    return validateModelResult(parsed, {
      provider: "groq",
      model: GROQ_MODEL,
      fallbackProduce: produceType,
    });
  } catch (validationError: unknown) {
    console.error("Invalid Groq response shape:", validationError);
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Groq returned an incomplete grading result. Please retry the analysis.",
    );
  }
}

async function analyzeWithGemini(
  file: Express.Multer.File,
  produceType: string,
  normalizedMimeType: string,
): Promise<AnalysisResult> {
  if (!ai) {
    throw new ServiceError(
      503,
      "AI_NOT_CONFIGURED",
      "GEMINI_API_KEY is missing. Add a valid key to .env and restart the server.",
    );
  }

  const base64Data = file.buffer.toString("base64");
  const geminiMimeType = normalizedMimeType === "image/jpg" ? "image/jpeg" : normalizedMimeType;
  const prompt = buildVisionPrompt(produceType);

  const response = await withTimeout(
    ai.models.generateContent({
      model: GEMINI_MODEL,
      contents: [
        {
          role: "user",
          parts: [
            { text: prompt },
            {
              inlineData: {
                data: base64Data,
                mimeType: geminiMimeType,
              },
            },
          ],
        },
      ],
      config: {
        responseMimeType: "application/json",
        temperature: 0.1,
        safetySettings: [
          { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold: HarmBlockThreshold.BLOCK_NONE },
          { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
          { category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold: HarmBlockThreshold.BLOCK_NONE },
          { category: HarmCategory.HARM_CATEGORY_HARASSMENT, threshold: HarmBlockThreshold.BLOCK_NONE },
        ],
      },
    }),
    GEMINI_TIMEOUT_MS,
    "Gemini analysis timed out. Please retry with a clearer or smaller image.",
  );

  const responseText = response.text;
  if (!responseText) {
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Gemini returned an empty response. Please retry with a clearer photo.",
    );
  }

  let parsed: unknown;
  try {
    parsed = parseJsonResponseText(responseText);
  } catch {
    console.error("Failed to parse Gemini JSON:", responseText.substring(0, 500));
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Gemini returned a malformed response. Please retry the analysis.",
    );
  }

  try {
    return validateModelResult(parsed, {
      provider: "gemini",
      model: GEMINI_MODEL,
      fallbackProduce: produceType,
    });
  } catch (validationError: unknown) {
    console.error("Invalid Gemini response shape:", validationError);
    throw new ServiceError(
      502,
      "INVALID_AI_RESPONSE",
      "Gemini returned an incomplete grading result. Please retry the analysis.",
    );
  }
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT) || 3000;

  app.use(cors());
  app.use(express.json());
  app.use(express.urlencoded({ extended: true }));

  app.get("/api/health", async (_req, res) => {
    if (ANALYSIS_PROVIDER === "ml") {
      const ml = await getMlHealth();
      const fallbackAvailable = Boolean(ML_FALLBACK_TO_GEMINI && ai);
      const effectiveReady = ml.ready || fallbackAvailable;
      return res.status(effectiveReady ? 200 : 503).json({
        status: ml.ready ? "ok" : "degraded",
        service: "AgriGrade AI",
        provider: "ml",
        model: "EfficientNet-B0 + YOLO11",
        ml_ready: ml.ready,
        ai_ready: effectiveReady,
        fallback_provider: "gemini",
        fallback_enabled: ML_FALLBACK_TO_GEMINI,
        fallback_available: fallbackAvailable,
        supported_produce: fallbackAvailable ? Array.from(ALLOWED_PRODUCE_TYPES) : ml.supportedProduce,
        code: ml.ready ? "READY" : fallbackAvailable ? "ML_FALLBACK_GEMINI_ACTIVE" : ml.code,
        message:
          !ml.ready && fallbackAvailable
            ? `${ml.message} Gemini Vision fallback is active.`
            : ml.message,
        upstream: ml.details,
      });
    }

    if (ANALYSIS_PROVIDER === "groq") {
      const aiReady = Boolean(GROQ_API_KEY);
      return res.status(aiReady ? 200 : 503).json({
        status: aiReady ? "ok" : "degraded",
        service: "AgriGrade AI",
        provider: "groq",
        model: GROQ_MODEL,
        ai_ready: aiReady,
        supported_produce: Array.from(ALLOWED_PRODUCE_TYPES),
        code: aiReady ? "READY" : "AI_NOT_CONFIGURED",
        message: aiReady
          ? `Groq Vision image analysis (${GROQ_MODEL}) is configured and ready.`
          : "GROQ_API_KEY is missing. Add a valid key to .env and restart the server.",
      });
    }

    if (ANALYSIS_PROVIDER !== "gemini") {
      return res.status(503).json({
        status: "degraded",
        service: "AgriGrade AI",
        provider: ANALYSIS_PROVIDER,
        ai_ready: false,
        code: "INVALID_ANALYSIS_PROVIDER",
        message: 'ANALYSIS_PROVIDER must be "groq", "gemini", or "ml".',
      });
    }

    const aiReady = Boolean(ai);
    return res.status(aiReady ? 200 : 503).json({
      status: aiReady ? "ok" : "degraded",
      service: "AgriGrade AI",
      provider: "gemini",
      model: GEMINI_MODEL,
      ai_ready: aiReady,
      supported_produce: Array.from(ALLOWED_PRODUCE_TYPES),
      code: aiReady ? "READY" : "AI_NOT_CONFIGURED",
      message: aiReady
        ? "Gemini image analysis is configured and ready."
        : "GEMINI_API_KEY is missing. Add a valid key to .env and restart the server.",
    });
  });

  app.post(
    "/api/analyze",
    (req, res, next) => {
      upload.single("image")(req, res, (err) => {
        if (err instanceof multer.MulterError) {
          if (err.code === "LIMIT_FILE_SIZE") {
            return sendError(res, 413, "IMAGE_TOO_LARGE", "Image is too large. Maximum file size is 10 MB.");
          }
          if (err.code === "LIMIT_UNEXPECTED_FILE" || err.code === "LIMIT_FILE_COUNT") {
            return sendError(res, 400, "INVALID_UPLOAD", "Please upload a single image using the 'image' field.");
          }
          return sendError(res, 400, "UPLOAD_ERROR", "Failed to process the uploaded image file.");
        }
        if (err) {
          console.error("Upload middleware error:", err);
          return sendError(res, 400, "UPLOAD_ERROR", "Failed to read the uploaded image file.");
        }
        next();
      });
    },
    async (req, res) => {
      try {
        const file = req.file;
        const rawProduceType = typeof req.body?.produce_type === "string" ? req.body.produce_type.trim() : "";
        const produceType = rawProduceType.toLowerCase();

        if (!produceType) {
          return sendError(res, 400, "MISSING_PRODUCE_TYPE", "Please select a produce type before grading.");
        }

        if (!ALLOWED_PRODUCE_TYPES.has(produceType)) {
          return sendError(
            res,
            400,
            "INVALID_PRODUCE_TYPE",
            "Unsupported produce type selected. Please choose one of the listed produce options.",
          );
        }

        if (!file) {
          return sendError(res, 400, "NO_IMAGE", "No image provided. Please select an image to analyze.");
        }

        if (!file.buffer || file.buffer.length === 0) {
          return sendError(res, 400, "EMPTY_IMAGE", "The uploaded image file is empty.");
        }

        const normalizedMimeType = (file.mimetype || "").trim().toLowerCase();
        if (!VALID_MIME_TYPES.has(normalizedMimeType)) {
          return sendError(
            res,
            415,
            "UNSUPPORTED_FORMAT",
            "Unsupported image format. Please upload a JPG, JPEG, PNG, or WEBP image.",
          );
        }

        if (!hasValidImageSignature(file.buffer)) {
          return sendError(
            res,
            400,
            "INVALID_IMAGE_FILE",
            "The uploaded file does not appear to be a valid JPG, PNG, or WEBP image.",
          );
        }

        if (ANALYSIS_PROVIDER === "ml") {
          try {
            const result = await analyzeWithMl(file, produceType);
            return res.json(result);
          } catch (error: unknown) {
            const mlError =
              error instanceof ServiceError
                ? error
                : new ServiceError(
                  503,
                  "ML_ANALYSIS_FAILED",
                  "The Python ML service could not analyze this image.",
                );

            if (ML_FALLBACK_TO_GEMINI && ai && ML_FALLBACK_ELIGIBLE_CODES.has(mlError.code)) {
              console.warn(
                `ML analysis unavailable (${mlError.code}); falling back to Gemini Vision.`,
              );
              const fallbackResult = await analyzeWithGemini(file, produceType, normalizedMimeType);
              return res.json({
                ...fallbackResult,
                fallback_used: true,
                fallback_reason: mlError.message,
              });
            }

            if (!(error instanceof ServiceError)) {
              console.error("Unexpected ML analysis error:", error);
            }
            return sendError(res, mlError.status, mlError.code, mlError.message);
          }
        }

        if (ANALYSIS_PROVIDER === "groq") {
          const result = await analyzeWithGroq(file, produceType, normalizedMimeType);
          return res.json(result);
        }

        if (ANALYSIS_PROVIDER !== "gemini") {
          return sendError(
            res,
            503,
            "INVALID_ANALYSIS_PROVIDER",
            'Server configuration error: ANALYSIS_PROVIDER must be "groq", "gemini", or "ml".',
          );
        }

        const result = await analyzeWithGemini(file, produceType, normalizedMimeType);
        return res.json(result);
      } catch (error: unknown) {
        const mapped = mapGeminiError(error);
        console.error("Analysis request failed:", {
          code: mapped.code,
          status: mapped.status,
          name: error instanceof Error ? error.name : typeof error,
        });
        return sendError(res, mapped.status, mapped.code, mapped.message);
      }
    },
  );

  // Return JSON 404 for unknown API routes instead of falling through to SPA HTML.
  app.use("/api", (_req, res) => {
    return sendError(res, 404, "NOT_FOUND", "API endpoint not found.");
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.use(
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction,
    ) => {
      console.error("Unhandled Express error:", err instanceof Error ? err.name : err);
      if (res.headersSent) return;
      return sendError(
        res,
        500,
        "INTERNAL_SERVER_ERROR",
        "An unexpected server error occurred. Please try again.",
      );
    },
  );

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
    console.log(`Analysis provider: ${ANALYSIS_PROVIDER}`);
    if (ANALYSIS_PROVIDER === "groq") {
      console.log(`Groq configured: ${Boolean(GROQ_API_KEY)} (model: ${GROQ_MODEL})`);
    } else if (ANALYSIS_PROVIDER === "gemini") {
      console.log(`Gemini configured: ${Boolean(ai)} (model: ${GEMINI_MODEL})`);
    } else if (ANALYSIS_PROVIDER === "ml") {
      console.log(`ML service: ${ML_API_URL}`);
      console.log(`Gemini fallback configured: ${Boolean(ML_FALLBACK_TO_GEMINI && ai)}`);
    }
  });
}

startServer();
