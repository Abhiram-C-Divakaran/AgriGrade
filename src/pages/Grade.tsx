import { useState, useRef, useEffect, useCallback } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  Camera,
  Upload,
  AlertCircle,
  RefreshCw,
  FileText,
  Download,
  CheckCircle,
  ChevronRight,
  AlertTriangle,
  Server,
  Database,
  X,
  Cpu,
  History as HistoryIcon,
} from 'lucide-react';
import {
  createInspectionFromAnalysis,
  generateInspectionId,
  saveInspection,
} from '../lib/inspectionStorage';

const produceOptions = [
  'Apple', 'Banana', 'Mango', 'Tomato', 'Orange',
  'Potato', 'Onion', 'Guava', 'Pomegranate', 'Capsicum', 'Other',
];

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
const VALID_MIME_TYPES = new Set(['image/jpeg', 'image/jpg', 'image/png', 'image/webp']);
const VALID_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];
const HEALTH_TIMEOUT_MS = 8_000;
const ANALYZE_TIMEOUT_MS = 65_000;

interface Ripeness {
  stage?: string;
  confidence?: number;
}

interface Defect {
  type?: string;
  confidence?: number;
  severity?: 'low' | 'medium' | 'high';
  affected_area_percent?: number;
  bbox?: [number, number, number, number];
  mask_polygon?: [number, number][];
}

interface ModelVersion {
  freshness?: string;
  defects?: string;
}

interface AnalysisResult {
  success?: boolean;
  ai_available?: boolean;
  provider?: string;
  model?: string;
  model_version?: ModelVersion;
  produce?: string;
  message?: string;
  quality_score?: number;
  grade?: 'A' | 'B' | 'C' | 'D' | 'Reject';
  ripeness?: Ripeness;
  defects?: Defect[];
  total_defect_area_percent?: number;
  recommendation?: string;
  model_confidence?: number;
  explanation?: string;
  apple_mask_polygon?: [number, number][];
  fallback_used?: boolean;
  fallback_reason?: string;
}

interface ServerHealth {
  state: 'checking' | 'online' | 'degraded' | 'offline';
  provider?: string;
  model?: string;
  code?: string;
  message?: string;
  supportedProduce?: string[];
  fallbackAvailable?: boolean;
}

const API_BASE_URL = (import.meta.env?.VITE_API_URL || '').replace(/\/$/, '');

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatProduceName(name?: string, fallback?: string): string {
  const value = (name || fallback || 'Produce').trim();
  if (!value) return 'Produce';
  return value.charAt(0).toUpperCase() + value.slice(1);
}

function formatProviderLabel(result: AnalysisResult): string | null {
  const provider = result.provider?.toLowerCase();
  if (provider === 'groq') {
    return result.model ? `Groq (${result.model})` : 'Groq Vision';
  }
  if (provider === 'gemini') {
    return result.model ? `Gemini (${result.model})` : 'Gemini Vision';
  }
  if (provider === 'ml') {
    const versions = [result.model_version?.freshness, result.model_version?.defects]
      .filter(Boolean)
      .join(' / ');
    if (versions) return `Custom ML Pipeline (${versions})`;
    return result.model ? `Custom ML (${result.model})` : 'Custom ML Pipeline';
  }
  if (result.model) return result.model;
  return null;
}

function isValidImageFile(file: File): boolean {
  const mime = (file.type || '').toLowerCase();
  if (mime) {
    return VALID_MIME_TYPES.has(mime);
  }
  const lowerName = file.name.toLowerCase();
  return VALID_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
}

async function prepareImageForUpload(file: File, maxDimension = 768): Promise<File> {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof Image === 'undefined') {
    return file;
  }

  return new Promise((resolve) => {
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();

    img.onload = () => {
      try {
        const width = img.naturalWidth || img.width;
        const height = img.naturalHeight || img.height;
        URL.revokeObjectURL(objectUrl);

        if (!width || !height) {
          resolve(file);
          return;
        }

        const longestSide = Math.max(width, height);
        if (longestSide <= maxDimension && file.size <= 1024 * 1024) {
          resolve(file);
          return;
        }

        const scale = Math.min(1, maxDimension / longestSide);
        const targetW = Math.max(1, Math.round(width * scale));
        const targetH = Math.max(1, Math.round(height * scale));
        const canvas = document.createElement('canvas');
        canvas.width = targetW;
        canvas.height = targetH;

        const ctx = canvas.getContext('2d');
        if (!ctx) {
          resolve(file);
          return;
        }
        ctx.drawImage(img, 0, 0, targetW, targetH);

        canvas.toBlob(
          (blob) => {
            if (!blob) {
              resolve(file);
              return;
            }
            const baseName = file.name.replace(/\.[^.]+$/, '') || 'produce';
            resolve(new File([blob], `${baseName}.jpg`, { type: 'image/jpeg' }));
          },
          'image/jpeg',
          0.85,
        );
      } catch {
        resolve(file);
      }
    };

    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      resolve(file);
    };

    img.src = objectUrl;
  });
}

export default function Grade() {
  const [step, setStep] = useState<1 | 2 | 3 | 4>(1);
  const [selectedProduce, setSelectedProduce] = useState<string>('');
  const [image, setImage] = useState<string | null>(null);
  const [fileToUpload, setFileToUpload] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [loadingStepText, setLoadingStepText] = useState('Uploading image...');
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saveNotice, setSaveNotice] = useState<{
    status: 'saved' | 'error';
    id?: string;
    message: string;
  } | null>(null);

  const [serverHealth, setServerHealth] = useState<ServerHealth>({ state: 'checking' });

  // Camera capture state
  const [isCameraOpen, setIsCameraOpen] = useState(false);
  const [isCameraStarting, setIsCameraStarting] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);

  // Submission & request lifecycle refs
  const isSubmittingRef = useRef(false);
  const lastSavedAnalysisIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const stopCamera = useCallback(() => {
    if (cameraStreamRef.current) {
      cameraStreamRef.current.getTracks().forEach((track) => track.stop());
      cameraStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsCameraOpen(false);
    setIsCameraStarting(false);
  }, []);

  const checkHealth = useCallback(async () => {
    setServerHealth((prev) => (prev.state === 'checking' ? prev : { ...prev, state: 'checking' }));
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

    try {
      const res = await fetch(`${API_BASE_URL}/api/health`, {
        signal: controller.signal,
      });

      const text = await res.text();
      let payload: Record<string, unknown> | null = null;
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }

      const provider = typeof payload?.provider === 'string' ? payload.provider : undefined;
      const model = typeof payload?.model === 'string' ? payload.model : undefined;
      const code = typeof payload?.code === 'string' ? payload.code : undefined;
      const message = typeof payload?.message === 'string' ? payload.message : undefined;
      const supportedProduce = Array.isArray(payload?.supported_produce)
        ? payload.supported_produce.filter((item): item is string => typeof item === 'string')
        : undefined;
      const fallbackAvailable = payload?.fallback_available === true;

      if (res.ok && payload?.ai_ready === true) {
        setServerHealth({
          state: 'online',
          provider,
          model,
          code,
          message,
          supportedProduce,
          fallbackAvailable,
        });
      } else {
        setServerHealth({
          state: 'degraded',
          provider,
          model,
          code,
          supportedProduce,
          fallbackAvailable,
          message:
            message ||
            'The backend server is running, but the configured analysis provider is not ready.',
        });
      }
    } catch (err: unknown) {
      const isAbort = err instanceof Error && err.name === 'AbortError';
      setServerHealth({
        state: 'offline',
        message: isAbort
          ? 'Health check timed out. The backend server is not responding.'
          : 'Cannot reach the AgriGrade backend server. Make sure the Express server is running.',
      });
    } finally {
      window.clearTimeout(timer);
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    if (isCameraOpen && videoRef.current && cameraStreamRef.current) {
      videoRef.current.srcObject = cameraStreamRef.current;
      videoRef.current.play().catch(() => {
        // Autoplay promise rejection can happen on some browsers; muted + playsInline handles playback.
      });
    }
  }, [isCameraOpen]);

  useEffect(() => {
    return () => {
      stopCamera();
      abortControllerRef.current?.abort();
    };
  }, [stopCamera]);

  const handleProduceSelect = (produce: string) => {
    stopCamera();
    setSelectedProduce(produce);
    setError(null);
    setStep(2);
  };

  const processSelectedFile = (file: File) => {
    if (!isValidImageFile(file)) {
      setError('Unsupported image format. Please upload a JPG, JPEG, PNG, or WEBP image.');
      return;
    }

    if (file.size === 0) {
      setError('The selected image file is empty. Please choose a valid image.');
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      setError(
        `Image is too large (${formatBytes(file.size)}). Maximum allowed file size is 10 MB.`,
      );
      return;
    }

    setError(null);
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setFileToUpload(file);
        setImage(reader.result);
      } else {
        setError('Could not read the selected image file. Please try another file.');
      }
    };
    reader.onerror = () => {
      setError('Failed to read the selected image file. Please try again.');
    };
    reader.readAsDataURL(file);
  };

  const handleImageUpload = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    // Reset input value so selecting the same file again still triggers onChange.
    e.target.value = '';
    if (!file) return;
    processSelectedFile(file);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    processSelectedFile(file);
  };

  const handleStartCamera = async () => {
    setError(null);

    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      setError(
        'Camera capture is not supported in this browser or context. Please upload an image file instead.',
      );
      return;
    }

    setIsCameraStarting(true);
    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' } },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      cameraStreamRef.current = stream;
      setIsCameraOpen(true);
    } catch (err: unknown) {
      const name = err instanceof Error ? err.name : '';
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        setError('Camera permission was denied. Allow camera access or upload an image file.');
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        setError('No camera was detected on this device. Please upload an image file instead.');
      } else {
        setError('Unable to access the camera. Please upload an image file instead.');
      }
    } finally {
      setIsCameraStarting(false);
    }
  };

  const handleCapturePhoto = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      setError('Camera preview is still loading. Please wait a moment and try capturing again.');
      return;
    }

    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      setError('Could not capture photo from camera. Please upload an image file instead.');
      return;
    }

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        stopCamera();
        if (!blob) {
          setError('Failed to encode captured photo. Please try again.');
          return;
        }
        const capturedFile = new File([blob], `produce-capture-${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        processSelectedFile(capturedFile);
      },
      'image/jpeg',
      0.92,
    );
  };

  const handleAnalyze = async () => {
    if (isSubmittingRef.current || isAnalyzing) return;

    if (!selectedProduce) {
      setError('Please select a produce type before analyzing.');
      setStep(1);
      return;
    }

    if (!fileToUpload || !image) {
      setError('Please select or capture an image before starting analysis.');
      return;
    }

    stopCamera();
    isSubmittingRef.current = true;
    setIsAnalyzing(true);
    setError(null);
    setResult(null);
    setSaveNotice(null);
    setStep(3);
    setLoadingStepText('Uploading image...');

    const analysisRunId = generateInspectionId();

    const controller = new AbortController();
    abortControllerRef.current = controller;
    let timedOut = false;

    const timeoutId = window.setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, ANALYZE_TIMEOUT_MS);

    const progressTimer = window.setTimeout(() => {
      setLoadingStepText('Analyzing produce quality...');
    }, 800);

    try {
      const uploadFile = await prepareImageForUpload(fileToUpload);
      const formData = new FormData();
      formData.append('image', uploadFile);
      formData.append('produce_type', selectedProduce.toLowerCase());

      const response = await fetch(`${API_BASE_URL}/api/analyze`, {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      });

      const responseText = await response.text();
      let parsed: unknown = null;
      try {
        parsed = JSON.parse(responseText);
      } catch {
        parsed = null;
      }

      if (!response.ok) {
        const errData = (parsed && typeof parsed === 'object' ? parsed : null) as Record<
          string,
          unknown
        > | null;
        const messageFromApi =
          (typeof errData?.message === 'string' && errData.message.trim()) ||
          (typeof errData?.details === 'string' && errData.details.trim()) ||
          (typeof errData?.detail === 'string' && errData.detail.trim()) ||
          (typeof errData?.error === 'string' && errData.error.trim()) ||
          null;

        if (response.status === 413) {
          throw new Error(messageFromApi || 'Image is too large. Maximum file size is 10 MB.');
        }
        if (response.status === 415) {
          throw new Error(
            messageFromApi || 'Unsupported image format. Please upload JPG, PNG, or WEBP.',
          );
        }
        if (response.status === 504) {
          throw new Error(
            messageFromApi || 'Analysis timed out on the server. Please retry with a clearer photo.',
          );
        }
        if (response.status === 503) {
          checkHealth();
          throw new Error(
            messageFromApi ||
            'The analysis service is currently unavailable. Check backend configuration and try again.',
          );
        }

        throw new Error(
          messageFromApi || `Image analysis failed (HTTP ${response.status}). Please try again.`,
        );
      }

      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('Server returned an invalid analysis response. Please try again.');
      }

      const data = parsed as AnalysisResult;
      const hasValidResult =
        data.ai_available === false ||
        typeof data.quality_score === 'number' ||
        typeof data.grade === 'string';

      if (!hasValidResult) {
        throw new Error('Server returned an incomplete grading result. Please try again.');
      }

      if (
        data.ai_available !== false &&
        data.success !== false &&
        lastSavedAnalysisIdRef.current !== analysisRunId
      ) {
        const record = createInspectionFromAnalysis(data, selectedProduce, analysisRunId);
        if (record) {
          const saveResult = saveInspection(record);
          if (saveResult.saved && saveResult.record) {
            lastSavedAnalysisIdRef.current = saveResult.record.id;
            setSaveNotice({
              status: 'saved',
              id: saveResult.record.id,
              message: `Saved to inspection history (${saveResult.record.id}).`,
            });
          } else if (!saveResult.duplicate) {
            setSaveNotice({
              status: 'error',
              message:
                saveResult.error ||
                'Grading succeeded, but the result could not be saved to browser storage.',
            });
          }
        }
      }

      setResult(data);
      setStep(4);
      checkHealth();
    } catch (err: unknown) {
      if (err instanceof Error && err.name === 'AbortError') {
        if (timedOut) {
          setError(
            'The analysis request timed out. The server took too long to respond—please try again.',
          );
        } else {
          setError('Analysis was cancelled.');
        }
      } else if (err instanceof TypeError) {
        setServerHealth({
          state: 'offline',
          message: 'Cannot reach the AgriGrade backend server. Make sure it is running.',
        });
        setError(
          'Cannot reach the backend server. Please verify that the AgriGrade Express server is running and try again.',
        );
      } else if (err instanceof Error) {
        setError(err.message || 'An unexpected error occurred during analysis.');
      } else {
        setError('An unexpected error occurred during analysis.');
      }
      setStep(2);
    } finally {
      window.clearTimeout(timeoutId);
      window.clearTimeout(progressTimer);
      abortControllerRef.current = null;
      isSubmittingRef.current = false;
      setIsAnalyzing(false);
    }
  };

  const handleCancelAnalysis = () => {
    abortControllerRef.current?.abort();
  };

  const resetProcess = () => {
    stopCamera();
    abortControllerRef.current?.abort();
    lastSavedAnalysisIdRef.current = null;
    setStep(1);
    setSelectedProduce('');
    setImage(null);
    setFileToUpload(null);
    setResult(null);
    setSaveNotice(null);
    setError(null);
  };

  const renderBoundingBoxes = () => {
    if (!result || !Array.isArray(result.defects) || result.defects.length === 0) return null;

    const hasPolygons =
      (Array.isArray(result.apple_mask_polygon) && result.apple_mask_polygon.length >= 3) ||
      result.defects.some((d) => Array.isArray(d.mask_polygon) && d.mask_polygon.length >= 3);

    const polygonLayer = hasPolygons ? (
      <svg
        key="segmentation-masks-svg"
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
        className="absolute inset-0 w-full h-full pointer-events-none"
      >
        {Array.isArray(result.apple_mask_polygon) && result.apple_mask_polygon.length >= 3 && (
          <polygon
            points={result.apple_mask_polygon.map(([x, y]) => `${x},${y}`).join(' ')}
            fill="rgba(16, 185, 129, 0.08)"
            stroke="rgba(16, 185, 129, 0.7)"
            strokeWidth="4"
            strokeDasharray="10 6"
          />
        )}
        {result.defects.map((defect, idx) => {
          if (!Array.isArray(defect.mask_polygon) || defect.mask_polygon.length < 3) return null;
          const severity = defect.severity || 'low';
          const fill =
            severity === 'high'
              ? 'rgba(239, 68, 68, 0.30)'
              : severity === 'medium'
                ? 'rgba(245, 158, 11, 0.28)'
                : 'rgba(234, 179, 8, 0.25)';
          const stroke =
            severity === 'high'
              ? 'rgba(239, 68, 68, 0.9)'
              : severity === 'medium'
                ? 'rgba(245, 158, 11, 0.9)'
                : 'rgba(234, 179, 8, 0.9)';
          return (
            <polygon
              key={`mask-${idx}`}
              points={defect.mask_polygon.map(([x, y]) => `${x},${y}`).join(' ')}
              fill={fill}
              stroke={stroke}
              strokeWidth="4"
            />
          );
        })}
      </svg>
    ) : null;

    const boxLayers = result.defects.map((defect, i) => {
      if (!Array.isArray(defect.bbox) || defect.bbox.length !== 4) return null;

      const [rawX1, rawY1, rawX2, rawY2] = defect.bbox;
      if (
        !Number.isFinite(rawX1) ||
        !Number.isFinite(rawY1) ||
        !Number.isFinite(rawX2) ||
        !Number.isFinite(rawY2)
      ) {
        return null;
      }

      const x1 = Math.max(0, Math.min(1000, rawX1));
      const y1 = Math.max(0, Math.min(1000, rawY1));
      const x2 = Math.max(0, Math.min(1000, rawX2));
      const y2 = Math.max(0, Math.min(1000, rawY2));
      if (x2 <= x1 || y2 <= y1) return null;

      const top = (y1 / 1000) * 100;
      const left = (x1 / 1000) * 100;
      const width = ((x2 - x1) / 1000) * 100;
      const height = ((y2 - y1) / 1000) * 100;

      const severity = defect.severity || 'low';
      const borderColor =
        severity === 'high'
          ? 'border-red-500'
          : severity === 'medium'
            ? 'border-amber-500'
            : 'border-yellow-400';
      const badgeColor =
        severity === 'high'
          ? 'bg-red-500'
          : severity === 'medium'
            ? 'bg-amber-500'
            : 'bg-yellow-500';
      const label = defect.type || 'Defect';
      const confidenceSuffix =
        typeof defect.confidence === 'number' && Number.isFinite(defect.confidence)
          ? ` (${(defect.confidence * 100).toFixed(0)}%)`
          : '';

      return (
        <div
          key={i}
          className={`absolute border-2 ${borderColor} bg-black/10 pointer-events-none`}
          style={{ top: `${top}%`, left: `${left}%`, width: `${width}%`, height: `${height}%` }}
        >
          <span
            className={`absolute -top-6 left-0 px-1 py-0.5 text-[10px] text-white font-bold whitespace-nowrap rounded-sm ${badgeColor}`}
          >
            {label}
            {confidenceSuffix}
          </span>
        </div>
      );
    });

    return (
      <>
        {polygonLayer}
        {boxLayers}
      </>
    );
  };

  const safeQualityScore =
    typeof result?.quality_score === 'number' && Number.isFinite(result.quality_score)
      ? Math.max(0, Math.min(100, Math.round(result.quality_score)))
      : null;

  const safeModelConfidence =
    typeof result?.model_confidence === 'number' && Number.isFinite(result.model_confidence)
      ? Math.max(0, Math.min(1, result.model_confidence))
      : null;

  const safeDefectArea =
    typeof result?.total_defect_area_percent === 'number' &&
      Number.isFinite(result.total_defect_area_percent)
      ? Math.max(0, Math.min(100, result.total_defect_area_percent))
      : null;

  const safeDefects = Array.isArray(result?.defects) ? result.defects : [];

  const hasSevereDefects =
    result?.grade === 'D' ||
    result?.grade === 'Reject' ||
    safeDefects.some((d) => d.severity === 'high');

  const providerLabel = result ? formatProviderLabel(result) : null;

  const healthBadgeStyle =
    serverHealth.state === 'online'
      ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
      : serverHealth.state === 'degraded'
        ? 'bg-amber-50 border-amber-200 text-amber-800'
        : serverHealth.state === 'offline'
          ? 'bg-red-50 border-red-200 text-red-700'
          : 'bg-slate-50 border-slate-200 text-slate-500';

  const healthBadgeText =
    serverHealth.state === 'online'
      ? serverHealth.code === 'ML_FALLBACK_GEMINI_ACTIVE'
        ? 'Fallback Active: Gemini'
        : serverHealth.provider === 'ml'
          ? 'AI Ready: ML Pipeline'
          : serverHealth.provider === 'groq'
            ? 'AI Ready: Groq'
            : 'AI Ready: Gemini'
      : serverHealth.state === 'degraded'
        ? serverHealth.provider === 'ml'
          ? 'ML Pipeline Not Ready'
          : serverHealth.provider === 'groq'
            ? 'Groq Not Ready'
            : serverHealth.provider === 'gemini'
              ? 'Gemini Not Ready'
              : 'AI Provider Not Ready'
        : serverHealth.state === 'offline'
          ? 'Backend Offline'
          : 'Checking Server...';

  const isMlProvider = serverHealth.provider === 'ml' && !serverHealth.fallbackAvailable;
  const supportedMlProduce = new Set(
    (serverHealth.supportedProduce || ['apple']).map((item) => item.toLowerCase()),
  );

  return (
    <div className="max-w-5xl mx-auto px-4 py-12 relative">
      {/* Progress Header & Status */}
      <div className="mb-8 flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-slate-900 mb-4">Grade Produce</h1>
          <div className="flex items-center flex-wrap text-sm font-medium text-slate-500 gap-y-2">
            <span className={step >= 1 ? 'text-emerald-600' : ''}>1. Select Produce</span>
            <ChevronRight className="w-4 h-4 mx-1" />
            <span className={step >= 2 ? 'text-emerald-600' : ''}>2. Upload Image</span>
            <ChevronRight className="w-4 h-4 mx-1" />
            <span className={step >= 3 ? 'text-emerald-600' : ''}>3. Analysis</span>
            <ChevronRight className="w-4 h-4 mx-1" />
            <span className={step >= 4 ? 'text-emerald-600' : ''}>4. Report</span>
          </div>
        </div>

        <div className="flex items-center gap-3 print:hidden">
          <div
            className={`flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-semibold ${healthBadgeStyle}`}
            title={serverHealth.message || healthBadgeText}
          >
            <Server className="w-3.5 h-3.5" />
            <span>{healthBadgeText}</span>
          </div>
          {(serverHealth.state === 'offline' || serverHealth.state === 'degraded') && (
            <button
              type="button"
              onClick={checkHealth}
              className="px-3 py-1.5 rounded-full border border-slate-200 bg-white text-slate-600 hover:bg-slate-50 text-xs font-medium flex items-center gap-1.5 transition-colors"
            >
              <RefreshCw className="w-3 h-3" /> Recheck
            </button>
          )}
        </div>
      </div>

      {/* Server Degraded / Offline Banner */}
      {(serverHealth.state === 'offline' || serverHealth.state === 'degraded') && (
        <div
          className={`p-4 rounded-xl mb-6 flex items-start gap-3 border text-sm ${serverHealth.state === 'offline'
            ? 'bg-red-50 border-red-200 text-red-800'
            : 'bg-amber-50 border-amber-200 text-amber-900'
            }`}
        >
          <AlertTriangle
            className={`w-5 h-5 flex-shrink-0 mt-0.5 ${serverHealth.state === 'offline' ? 'text-red-500' : 'text-amber-600'
              }`}
          />
          <div className="flex-1">
            <h4 className="font-semibold">
              {serverHealth.state === 'offline'
                ? 'Backend Server Unavailable'
                : 'Analysis Provider Not Ready'}
            </h4>
            <p className="mt-0.5">{serverHealth.message}</p>
          </div>
        </div>
      )}

      {/* Analysis / Validation Error Banner */}
      {error && (
        <div
          role="alert"
          className="bg-red-50 text-red-800 p-4 rounded-xl mb-8 flex items-start justify-between gap-3 border border-red-200"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5 text-red-600" />
            <div>
              <h4 className="font-bold">Analysis Error</h4>
              <p className="text-sm mt-0.5">{error}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setError(null)}
            aria-label="Dismiss error"
            className="text-red-500 hover:text-red-700 p-1 rounded"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Step 1: Select Produce */}
      {step === 1 && (
        <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-6">
            <h2 className="text-xl font-semibold">What type of produce are you grading?</h2>
            {isMlProvider && (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-800 bg-amber-50 border border-amber-200 px-3 py-1 rounded-full">
                <Cpu className="w-3.5 h-3.5" />
                Custom ML mode currently supports Apple only
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {produceOptions.map((p) => {
              const supportedByActiveMl = !isMlProvider || supportedMlProduce.has(p.toLowerCase());
              return (
                <button
                  type="button"
                  key={p}
                  onClick={() => handleProduceSelect(p)}
                  className={`bg-white border rounded-xl p-6 text-center transition-all group ${supportedByActiveMl
                    ? 'border-slate-200 hover:border-emerald-500 hover:shadow-md'
                    : 'border-slate-200/80 opacity-75 hover:border-amber-400 hover:shadow-sm'
                    }`}
                >
                  <div className="w-12 h-12 bg-slate-50 rounded-full mx-auto mb-4 flex items-center justify-center group-hover:bg-emerald-50 transition-colors">
                    <LeafIcon name={p} />
                  </div>
                  <span className="font-medium text-slate-700 group-hover:text-emerald-700 block">
                    {p}
                  </span>
                  {isMlProvider && (
                    <span
                      className={`inline-block mt-2 text-[10px] font-semibold px-2 py-0.5 rounded-full ${supportedByActiveMl
                        ? 'bg-emerald-50 text-emerald-700'
                        : 'bg-slate-100 text-slate-500'
                        }`}
                    >
                      {supportedByActiveMl ? 'ML Supported' : 'Gemini Only'}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Step 2: Upload / Capture Image */}
      {step === 2 && (
        <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="text-xl font-semibold">Upload Image for {selectedProduce}</h2>
              {serverHealth.provider === 'ml' && selectedProduce.toLowerCase() !== 'apple' && (
                <p className="text-xs text-amber-700 mt-1">
                  Note: The local ML pipeline currently supports Apple only. Switch to Apple or use
                  the Gemini provider for {selectedProduce}.
                </p>
              )}
            </div>
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={() => {
                stopCamera();
                setStep(1);
              }}
              className="text-sm text-slate-500 hover:text-slate-700 disabled:opacity-50"
            >
              Change Produce
            </button>
          </div>

          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`bg-white border-2 border-dashed rounded-2xl p-8 sm:p-10 text-center relative transition-colors ${isDragging ? 'border-emerald-500 bg-emerald-50/40' : 'border-slate-300'
              }`}
          >
            {isCameraOpen ? (
              <div className="flex flex-col items-center">
                <div className="w-full max-w-lg rounded-xl overflow-hidden bg-slate-900 mb-4 border border-slate-200 shadow-sm">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="w-full max-h-80 object-contain"
                  />
                </div>
                <p className="text-xs text-slate-500 mb-4">
                  Position the {selectedProduce.toLowerCase()} clearly in frame with good lighting.
                </p>
                <div className="flex flex-wrap justify-center gap-3">
                  <button
                    type="button"
                    onClick={stopCamera}
                    className="px-5 py-2.5 border border-slate-200 text-slate-600 rounded-lg hover:bg-slate-50 font-medium transition-colors"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={handleCapturePhoto}
                    className="px-6 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg font-medium flex items-center gap-2 transition-colors shadow-sm"
                  >
                    <Camera className="w-4 h-4" /> Capture Photo
                  </button>
                </div>
              </div>
            ) : image && fileToUpload ? (
              <div className="flex flex-col items-center">
                <img
                  src={image}
                  alt="Selected produce preview"
                  className="max-h-80 rounded-lg object-contain mb-4 shadow-sm border border-slate-100"
                />
                <p className="text-xs text-slate-500 mb-6">
                  {fileToUpload.name} • {formatBytes(fileToUpload.size)}
                </p>
                <div className="flex flex-wrap justify-center gap-4">
                  <button
                    type="button"
                    disabled={isAnalyzing}
                    onClick={() => {
                      setImage(null);
                      setFileToUpload(null);
                      setError(null);
                    }}
                    className="px-4 py-2 border border-slate-200 text-slate-600 rounded-lg hover:bg-slate-50 transition-colors disabled:opacity-50"
                  >
                    Replace Image
                  </button>
                  <button
                    type="button"
                    onClick={handleAnalyze}
                    disabled={isAnalyzing || !fileToUpload}
                    className="px-6 py-2 bg-emerald-600 hover:bg-emerald-700 disabled:bg-slate-400 disabled:cursor-not-allowed text-white rounded-lg font-medium flex items-center gap-2 transition-colors shadow-sm"
                  >
                    <RefreshCw className={`w-4 h-4 ${isAnalyzing ? 'animate-spin' : ''}`} />
                    {isAnalyzing ? 'Analyzing...' : 'Analyze Quality'}
                  </button>
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center">
                <div className="w-16 h-16 bg-emerald-50 text-emerald-600 rounded-full flex items-center justify-center mb-4">
                  <Upload className="w-8 h-8" />
                </div>
                <p className="text-lg font-medium text-slate-900 mb-2">
                  {isDragging ? 'Drop your image here' : 'Drag and drop your image here'}
                </p>
                <p className="text-slate-500 mb-6 max-w-sm">
                  Accepted formats: JPG, JPEG, PNG, WEBP (Max 10 MB)
                </p>

                <div className="flex flex-wrap justify-center gap-4">
                  <label className="cursor-pointer bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-lg font-medium transition-colors shadow-sm flex items-center gap-2">
                    <Upload className="w-4 h-4" /> Browse Files
                    <input
                      ref={fileInputRef}
                      type="file"
                      className="hidden"
                      accept="image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp"
                      onChange={handleImageUpload}
                    />
                  </label>
                  <button
                    type="button"
                    onClick={handleStartCamera}
                    disabled={isCameraStarting}
                    className="bg-white border border-slate-200 hover:bg-slate-50 disabled:opacity-60 text-slate-700 px-6 py-3 rounded-lg font-medium transition-colors flex items-center gap-2"
                  >
                    <Camera className="w-4 h-4" />
                    {isCameraStarting ? 'Starting Camera...' : 'Take Photo'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Step 3: Loading / Analysis */}
      {step === 3 && (
        <div className="animate-in fade-in duration-500 text-center py-20">
          <div className="relative w-24 h-24 mx-auto mb-8">
            <div className="absolute inset-0 border-4 border-slate-100 rounded-full"></div>
            <div className="absolute inset-0 border-4 border-emerald-500 rounded-full border-t-transparent animate-spin"></div>
            <div className="absolute inset-0 flex items-center justify-center">
              <RefreshCw className="w-8 h-8 text-emerald-600 animate-pulse" />
            </div>
          </div>
          <h2 className="text-2xl font-bold text-slate-900 mb-4">{loadingStepText}</h2>
          <div className="max-w-md mx-auto space-y-3 text-slate-600 mb-8">
            <p
              className={`flex items-center justify-center gap-2 ${loadingStepText !== 'Uploading image...' ? 'text-emerald-700' : ''
                }`}
            >
              <CheckCircle
                className={`w-4 h-4 ${loadingStepText !== 'Uploading image...' ? 'text-emerald-500' : 'text-slate-300'
                  }`}
              />
              Uploading image to backend
            </p>
            <p
              className={`flex items-center justify-center gap-2 ${loadingStepText === 'Analyzing produce quality...' ? 'text-emerald-700' : ''
                }`}
            >
              <CheckCircle
                className={`w-4 h-4 ${loadingStepText === 'Analyzing produce quality...'
                  ? 'text-emerald-500'
                  : 'text-slate-300'
                  }`}
              />
              Inspecting ripeness, freshness & defects
            </p>
          </div>
          <button
            type="button"
            onClick={handleCancelAnalysis}
            className="px-4 py-2 text-sm text-slate-600 border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors"
          >
            Cancel Analysis
          </button>
        </div>
      )}

      {/* Step 4: Report */}
      {step === 4 && result && (
        <div className="animate-in fade-in slide-in-from-bottom-4 duration-500">
          {result.ai_available === false ? (
            <div className="bg-white rounded-2xl p-10 border border-slate-200 shadow-sm text-center">
              <div className="w-20 h-20 bg-emerald-50 rounded-full flex items-center justify-center mx-auto mb-6">
                <CheckCircle className="w-10 h-10 text-emerald-500" />
              </div>
              <h2 className="text-3xl font-bold text-slate-900 mb-4">
                Image uploaded successfully.
              </h2>
              <p className="text-xl text-slate-600 mb-10">
                {result.message || 'AI model is not connected yet.'}
              </p>

              <div className="max-w-md mx-auto bg-slate-50 p-6 rounded-xl border border-slate-100 mb-10">
                <h3 className="font-semibold text-slate-800 mb-4 text-left">Pipeline Status</h3>
                <div className="space-y-3">
                  <div className="flex justify-between items-center pb-2 border-b border-slate-200">
                    <span className="text-slate-600 flex items-center gap-2">
                      <Server className="w-4 h-4" /> Backend Server
                    </span>
                    <span className="bg-emerald-100 text-emerald-800 text-xs font-bold px-2 py-1 rounded">
                      Connected
                    </span>
                  </div>
                  <div className="flex justify-between items-center pb-2 border-b border-slate-200">
                    <span className="text-slate-600 flex items-center gap-2">
                      <Upload className="w-4 h-4" /> Image Upload
                    </span>
                    <span className="bg-emerald-100 text-emerald-800 text-xs font-bold px-2 py-1 rounded">
                      Successful
                    </span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-slate-600 flex items-center gap-2">
                      <Database className="w-4 h-4" /> AI Model
                    </span>
                    <span className="bg-slate-200 text-slate-700 text-xs font-bold px-2 py-1 rounded">
                      Not connected
                    </span>
                  </div>
                </div>
              </div>

              <button
                type="button"
                onClick={resetProcess}
                className="px-6 py-3 bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 font-medium inline-flex items-center gap-2"
              >
                <RefreshCw className="w-4 h-4" /> Start Over
              </button>
            </div>
          ) : (
            <>
              {saveNotice && (
                <div
                  className={`p-3.5 rounded-xl mb-6 flex flex-wrap items-center justify-between gap-3 border text-sm print:hidden ${saveNotice.status === 'saved'
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                    : 'bg-amber-50 border-amber-200 text-amber-900'
                    }`}
                >
                  <div className="flex items-center gap-2.5">
                    {saveNotice.status === 'saved' ? (
                      <CheckCircle className="w-4 h-4 text-emerald-600 flex-shrink-0" />
                    ) : (
                      <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0" />
                    )}
                    <span className="font-medium">{saveNotice.message}</span>
                  </div>
                  {saveNotice.status === 'saved' && (
                    <Link
                      to="/history"
                      className="inline-flex items-center gap-1.5 text-emerald-700 hover:text-emerald-900 font-semibold underline-offset-2 hover:underline"
                    >
                      <HistoryIcon className="w-4 h-4" /> View History
                    </Link>
                  )}
                </div>
              )}

              {result.fallback_used && (
                <div className="bg-amber-50 border border-amber-200 text-amber-900 p-3.5 rounded-xl mb-6 flex items-start gap-2.5 text-sm">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 text-amber-600 mt-0.5" />
                  <div>
                    <span className="font-semibold">Gemini fallback used:</span>{' '}
                    <span>
                      {result.fallback_reason ||
                        'Primary Apple ML pipeline was unavailable for this request.'}
                    </span>
                  </div>
                </div>
              )}

              {hasSevereDefects && (
                <div className="bg-red-50 border-l-4 border-red-500 p-4 mb-6 rounded-r-lg shadow-sm flex items-start gap-3 text-red-800">
                  <AlertTriangle className="w-6 h-6 flex-shrink-0 text-red-500" />
                  <div>
                    <h3 className="font-bold">Severe Defects Detected</h3>
                    <p className="text-sm mt-1">
                      This produce has been flagged with severe defects (such as rot, mold, or
                      extensive damage) and is unsuitable for normal retail.
                    </p>
                  </div>
                </div>
              )}

              <div className="flex flex-col md:flex-row justify-between items-start md:items-center mb-8 gap-4">
                <div>
                  <h2 className="text-2xl font-bold text-slate-900">AI Quality Report</h2>
                  <p className="text-slate-500">
                    Analysis complete for {formatProduceName(result.produce, selectedProduce)}
                  </p>
                  {providerLabel && (
                    <div className="inline-flex items-center gap-1.5 mt-2 px-2.5 py-1 rounded-full bg-slate-100 text-slate-600 text-xs font-medium">
                      <Cpu className="w-3.5 h-3.5 text-emerald-600" />
                      <span>Provider: {providerLabel}</span>
                    </div>
                  )}
                </div>
                <div className="flex gap-3 print:hidden">
                  <button
                    type="button"
                    onClick={() => window.print()}
                    className="px-4 py-2 bg-white border border-slate-200 text-slate-700 rounded-lg hover:bg-slate-50 flex items-center gap-2 font-medium"
                  >
                    <Download className="w-4 h-4" /> Download PDF
                  </button>
                  <button
                    type="button"
                    onClick={resetProcess}
                    className="px-4 py-2 bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 flex items-center gap-2 font-medium"
                  >
                    Grade Another
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
                <div className="lg:col-span-1 space-y-6">
                  {/* Grade Card */}
                  <div className="bg-white rounded-2xl p-6 shadow-sm border border-slate-100 flex flex-col items-center justify-center text-center">
                    <div className="text-slate-500 font-medium mb-2">Overall Quality Grade</div>
                    <div
                      className={`text-6xl font-black mb-2 ${result.grade === 'A'
                        ? 'text-emerald-600'
                        : result.grade === 'B'
                          ? 'text-blue-600'
                          : result.grade === 'C'
                            ? 'text-amber-500'
                            : 'text-red-600'
                        }`}
                    >
                      {result.grade || 'N/A'}
                    </div>
                    <div className="text-lg font-bold text-slate-900 mb-4">
                      Score: {safeQualityScore !== null ? `${safeQualityScore} / 100` : 'N/A'}
                    </div>

                    {safeQualityScore !== null && (
                      <div className="w-full bg-slate-100 rounded-full h-2.5 mb-6">
                        <div
                          className={`h-2.5 rounded-full ${safeQualityScore >= 90
                            ? 'bg-emerald-500'
                            : safeQualityScore >= 75
                              ? 'bg-blue-500'
                              : safeQualityScore >= 55
                                ? 'bg-amber-500'
                                : 'bg-red-500'
                            }`}
                          style={{ width: `${safeQualityScore}%` }}
                        ></div>
                      </div>
                    )}

                    {safeModelConfidence !== null && safeModelConfidence < 0.6 && (
                      <div className="w-full mt-2 text-xs text-amber-700 bg-amber-50 p-2 rounded border border-amber-100 flex items-center gap-1 text-left">
                        <AlertCircle className="w-4 h-4 flex-shrink-0" />
                        Low-confidence result — manual inspection recommended.
                      </div>
                    )}
                    {safeModelConfidence !== null && (
                      <div className="w-full text-xs text-slate-500 text-left mt-2 border-t border-slate-100 pt-3">
                        <span className="font-semibold text-slate-700">Model Confidence:</span>{' '}
                        {(safeModelConfidence * 100).toFixed(1)}%
                      </div>
                    )}
                  </div>

                  {/* Freshness / Ripeness & Surface Card */}
                  <div className="bg-white rounded-2xl p-6 shadow-sm border border-slate-100">
                    <h3 className="font-bold text-slate-900 mb-4 flex items-center gap-2">
                      <FileText className="w-5 h-5 text-emerald-600" /> Metrics
                    </h3>

                    <div className="space-y-4">
                      {result.ripeness?.stage && (
                        <div>
                          <div className="flex justify-between items-end mb-1">
                            <span className="text-sm font-medium text-slate-500">
                              Freshness / Ripeness
                            </span>
                            <span
                              className={`text-sm font-bold ${result.ripeness.stage.toLowerCase() === 'decayed'
                                ? 'text-red-600'
                                : 'text-slate-900'
                                }`}
                            >
                              {result.ripeness.stage}
                            </span>
                          </div>
                          {typeof result.ripeness.confidence === 'number' &&
                            Number.isFinite(result.ripeness.confidence) && (
                              <div className="text-xs text-slate-400">
                                Confidence: {(result.ripeness.confidence * 100).toFixed(0)}%
                              </div>
                            )}
                        </div>
                      )}

                      {safeDefectArea !== null && (
                        <div>
                          <div className="flex justify-between items-end mb-1">
                            <span className="text-sm font-medium text-slate-500">
                              Affected Surface Area
                            </span>
                            <span
                              className={`text-sm font-bold ${safeDefectArea > 15 ? 'text-red-600' : 'text-slate-900'
                                }`}
                            >
                              {safeDefectArea.toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full bg-slate-100 rounded-full h-1.5">
                            <div
                              className={`h-1.5 rounded-full ${safeDefectArea > 20
                                ? 'bg-red-500'
                                : safeDefectArea > 5
                                  ? 'bg-amber-500'
                                  : 'bg-emerald-500'
                                }`}
                              style={{ width: `${safeDefectArea}%` }}
                            ></div>
                          </div>
                        </div>
                      )}

                      <div className="pt-2 border-t border-slate-100">
                        <span className="text-sm font-medium text-slate-500 block mb-1">
                          Size Estimation
                        </span>
                        <span className="text-sm text-slate-600 italic">
                          Size unavailable — place a reference object or calibration marker beside
                          the produce.
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-2 space-y-6">
                  {/* Image Preview with Bounding Boxes */}
                  <div className="bg-slate-900 rounded-2xl overflow-hidden relative shadow-md flex justify-center items-center h-80 w-full border border-slate-800">
                    {image ? (
                      <div className="relative h-full inline-block">
                        <img
                          src={image}
                          alt="Analyzed Produce"
                          className="h-full w-auto object-contain"
                        />
                        {renderBoundingBoxes()}
                      </div>
                    ) : (
                      <span className="text-slate-500">No image available</span>
                    )}
                  </div>

                  {/* Defects List */}
                  <div className="bg-white rounded-2xl p-6 shadow-sm border border-slate-100">
                    <h3 className="font-bold text-slate-900 mb-4 flex items-center gap-2">
                      <AlertCircle className="w-5 h-5 text-amber-500" /> Detected Defects
                    </h3>
                    {safeDefects.length > 0 ? (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        {safeDefects.map((defect, i) => {
                          const severity = defect.severity || 'low';
                          const areaText =
                            typeof defect.affected_area_percent === 'number' &&
                              Number.isFinite(defect.affected_area_percent)
                              ? `Area: ${defect.affected_area_percent.toFixed(1)}%`
                              : null;
                          const confText =
                            typeof defect.confidence === 'number' &&
                              Number.isFinite(defect.confidence)
                              ? `Conf: ${(defect.confidence * 100).toFixed(0)}%`
                              : null;
                          const metaText = [areaText, confText].filter(Boolean).join(' | ');

                          return (
                            <div
                              key={i}
                              className={`flex items-start justify-between p-3 border rounded-lg ${severity === 'high'
                                ? 'bg-red-50 border-red-100'
                                : severity === 'medium'
                                  ? 'bg-amber-50 border-amber-100'
                                  : 'bg-yellow-50 border-yellow-100'
                                }`}
                            >
                              <div>
                                <div
                                  className={`font-semibold capitalize ${severity === 'high'
                                    ? 'text-red-900'
                                    : severity === 'medium'
                                      ? 'text-amber-900'
                                      : 'text-yellow-900'
                                    }`}
                                >
                                  {(defect.type || 'Unknown defect').replace(/_/g, ' ')}
                                </div>
                                {metaText && (
                                  <div
                                    className={`text-xs ${severity === 'high'
                                      ? 'text-red-700'
                                      : severity === 'medium'
                                        ? 'text-amber-700'
                                        : 'text-yellow-700'
                                      }`}
                                  >
                                    {metaText}
                                  </div>
                                )}
                              </div>
                              <div
                                className={`px-2 py-0.5 text-[10px] uppercase font-bold rounded-full ${severity === 'high'
                                  ? 'bg-red-200 text-red-800'
                                  : severity === 'medium'
                                    ? 'bg-amber-200 text-amber-800'
                                    : 'bg-yellow-200 text-yellow-800'
                                  }`}
                              >
                                {severity}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    ) : (
                      <div className="p-4 bg-emerald-50 text-emerald-700 rounded-lg flex items-center gap-2">
                        <CheckCircle className="w-5 h-5" /> No defects detected on visible surfaces.
                      </div>
                    )}
                  </div>

                  {/* Recommendation and Explanation */}
                  <div className="bg-emerald-900 rounded-2xl p-6 shadow-sm text-white">
                    <h3 className="font-bold mb-2 text-emerald-100">Recommendation</h3>
                    <p className="text-lg leading-relaxed mb-6 font-medium">
                      {result.recommendation
                        ? `"${result.recommendation}"`
                        : 'No specific recommendation returned.'}
                    </p>

                    {result.explanation && (
                      <>
                        <h3 className="font-bold mb-2 text-emerald-100">Analysis Explanation</h3>
                        <p className="text-emerald-50 text-sm leading-relaxed">
                          {result.explanation}
                        </p>
                      </>
                    )}
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

function LeafIcon({ name }: { name: string }) {
  return <span className="text-xl font-bold text-slate-400">{name[0]}</span>;
}
