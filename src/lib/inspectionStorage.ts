export const INSPECTIONS_STORAGE_KEY = 'agrigrade_inspections_v1';
export const INSPECTIONS_UPDATED_EVENT = 'agrigrade:inspections-updated';

export type QualityGrade = 'A' | 'B' | 'C' | 'D' | 'Reject';
export type DefectSeverity = 'low' | 'medium' | 'high';
export type DateFilterRange = 'all' | 'today' | '7d' | '30d';

export interface InspectionDefect {
  type: string;
  severity: DefectSeverity;
  confidence?: number;
  affected_area_percent?: number;
}

export interface InspectionModelVersion {
  freshness?: string;
  defects?: string;
}

export interface InspectionRecord {
  id: string;
  produce: string;
  date: string;
  timestamp: string;
  quality_score: number;
  grade: QualityGrade;
  freshness_stage?: string;
  freshness_confidence?: number;
  defects: InspectionDefect[];
  total_defect_area_percent?: number;
  recommendation: string;
  explanation?: string;
  model_confidence?: number;
  provider: string;
  model?: string;
  model_version?: InspectionModelVersion;
}

export interface DailyTrendPoint {
  date: string;
  label: string;
  count: number;
  averageScore: number | null;
}

export interface DefectFrequencyItem {
  key: string;
  name: string;
  count: number;
}

export interface InspectionStats {
  totalInspected: number;
  inspectionsToday: number;
  averageScore: number;
  gradeDistribution: Record<QualityGrade, number>;
  gradeACount: number;
  gradeBCount: number;
  gradeCCount: number;
  gradeDCount: number;
  rejectionCount: number;
  rejectionRate: number;
  defectCounts: Record<string, number>;
  topDefects: DefectFrequencyItem[];
  totalDefects: number;
  sevenDayTrend: DailyTrendPoint[];
  recentTrend: Array<{
    date: string;
    averageScore: number;
    count: number;
  }>;
}

export interface AnalysisResponseLike {
  success?: boolean;
  ai_available?: boolean;
  provider?: string;
  model?: string;
  model_version?: InspectionModelVersion;
  produce?: string;
  quality_score?: number;
  grade?: string;
  ripeness?: {
    stage?: string;
    confidence?: number;
  };
  defects?: Array<{
    type?: string;
    confidence?: number;
    severity?: string;
    affected_area_percent?: number;
  }>;
  total_defect_area_percent?: number;
  recommendation?: string;
  model_confidence?: number;
  explanation?: string;
}

export interface SaveInspectionResult {
  saved: boolean;
  duplicate: boolean;
  record: InspectionRecord | null;
  error?: string;
}

export interface InspectionFilterOptions {
  search?: string;
  grade?: string;
  dateRange?: DateFilterRange;
}

const VALID_GRADES = new Set<QualityGrade>(['A', 'B', 'C', 'D', 'Reject']);
const VALID_SEVERITIES = new Set<DefectSeverity>(['low', 'medium', 'high']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function getStorage(): Storage | null {
  try {
    if (typeof globalThis === 'undefined' || !('localStorage' in globalThis)) {
      return null;
    }
    const storage = globalThis.localStorage;
    const probeKey = '__agrigrade_storage_probe__';
    storage.setItem(probeKey, '1');
    storage.removeItem(probeKey);
    return storage;
  } catch {
    return null;
  }
}

function dispatchInspectionsUpdated(): void {
  try {
    if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
      window.dispatchEvent(new CustomEvent(INSPECTIONS_UPDATED_EVENT));
    }
  } catch {
    // Ignore environments without CustomEvent/window support.
  }
}

function formatLocalDate(date: Date): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
}

function normalizeProduceLabel(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return 'Produce';
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}

function normalizeGrade(value: unknown): QualityGrade | null {
  if (typeof value !== 'string') return null;
  const cleaned = value.trim();
  if (VALID_GRADES.has(cleaned as QualityGrade)) {
    return cleaned as QualityGrade;
  }
  const lower = cleaned.toLowerCase();
  if (lower === 'a' || lower === 'grade a') return 'A';
  if (lower === 'b' || lower === 'grade b') return 'B';
  if (lower === 'c' || lower === 'grade c') return 'C';
  if (lower === 'd' || lower === 'grade d') return 'D';
  if (lower === 'reject' || lower === 'rejected') return 'Reject';
  return null;
}

function normalizeSeverity(value: unknown): DefectSeverity {
  if (typeof value === 'string') {
    const lower = value.trim().toLowerCase();
    if (VALID_SEVERITIES.has(lower as DefectSeverity)) {
      return lower as DefectSeverity;
    }
  }
  return 'low';
}

function clampNumber(value: unknown, min: number, max: number): number | undefined {
  if (typeof value !== 'number' || !Number.isFinite(value)) return undefined;
  return Math.max(min, Math.min(max, value));
}

function sanitizeDefects(raw: unknown): InspectionDefect[] {
  if (!Array.isArray(raw)) return [];

  const sanitized: InspectionDefect[] = [];
  for (const item of raw) {
    if (!isRecord(item)) continue;
    const type = typeof item.type === 'string' && item.type.trim() ? item.type.trim() : null;
    if (!type) continue;

    const severity = normalizeSeverity(item.severity);
    const confidence = clampNumber(item.confidence, 0, 1);
    const affectedArea = clampNumber(item.affected_area_percent, 0, 100);

    sanitized.push({
      type,
      severity,
      ...(confidence !== undefined ? { confidence } : {}),
      ...(affectedArea !== undefined ? { affected_area_percent: affectedArea } : {}),
    });
  }
  return sanitized;
}

function sanitizeModelVersion(raw: unknown): InspectionModelVersion | undefined {
  if (!isRecord(raw)) return undefined;
  const freshness =
    typeof raw.freshness === 'string' && raw.freshness.trim() ? raw.freshness.trim() : undefined;
  const defects =
    typeof raw.defects === 'string' && raw.defects.trim() ? raw.defects.trim() : undefined;

  if (!freshness && !defects) return undefined;
  return {
    ...(freshness ? { freshness } : {}),
    ...(defects ? { defects } : {}),
  };
}

export function validateInspectionRecord(raw: unknown): InspectionRecord | null {
  if (!isRecord(raw)) return null;

  const id = typeof raw.id === 'string' && raw.id.trim() ? raw.id.trim() : null;
  if (!id) return null;

  const produce =
    typeof raw.produce === 'string' && raw.produce.trim()
      ? normalizeProduceLabel(raw.produce)
      : null;
  if (!produce) return null;

  const score = clampNumber(raw.quality_score, 0, 100);
  if (score === undefined) return null;

  const grade = normalizeGrade(raw.grade);
  if (!grade) return null;

  const rawTimestamp = typeof raw.timestamp === 'string' ? raw.timestamp.trim() : '';
  const parsedTime = rawTimestamp ? new Date(rawTimestamp) : null;
  const validDateObj =
    parsedTime && !Number.isNaN(parsedTime.getTime()) ? parsedTime : null;

  const rawDate = typeof raw.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(raw.date.trim())
    ? raw.date.trim()
    : null;

  if (!validDateObj && !rawDate) return null;

  const timestamp = validDateObj
    ? validDateObj.toISOString()
    : new Date(`${rawDate}T00:00:00.000Z`).toISOString();
  const date = rawDate || formatLocalDate(validDateObj!);

  const freshnessStage =
    typeof raw.freshness_stage === 'string' && raw.freshness_stage.trim()
      ? raw.freshness_stage.trim()
      : undefined;
  const freshnessConfidence = clampNumber(raw.freshness_confidence, 0, 1);
  const totalDefectArea = clampNumber(raw.total_defect_area_percent, 0, 100);
  const modelConfidence = clampNumber(raw.model_confidence, 0, 1);

  const recommendation =
    typeof raw.recommendation === 'string' && raw.recommendation.trim()
      ? raw.recommendation.trim()
      : 'No recommendation provided.';

  const explanation =
    typeof raw.explanation === 'string' && raw.explanation.trim()
      ? raw.explanation.trim()
      : undefined;

  const provider =
    typeof raw.provider === 'string' && raw.provider.trim()
      ? raw.provider.trim().toLowerCase()
      : 'unknown';

  const model =
    typeof raw.model === 'string' && raw.model.trim() ? raw.model.trim() : undefined;

  const modelVersion = sanitizeModelVersion(raw.model_version);

  return {
    id,
    produce,
    date,
    timestamp,
    quality_score: Math.round(score),
    grade,
    ...(freshnessStage ? { freshness_stage: freshnessStage } : {}),
    ...(freshnessConfidence !== undefined ? { freshness_confidence: freshnessConfidence } : {}),
    defects: sanitizeDefects(raw.defects),
    ...(totalDefectArea !== undefined ? { total_defect_area_percent: totalDefectArea } : {}),
    recommendation,
    ...(explanation ? { explanation } : {}),
    ...(modelConfidence !== undefined ? { model_confidence: modelConfidence } : {}),
    provider,
    ...(model ? { model } : {}),
    ...(modelVersion ? { model_version: modelVersion } : {}),
  };
}

export function generateInspectionId(existingIds?: Set<string>): string {
  const now = new Date();
  const datePart = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(
    now.getDate(),
  ).padStart(2, '0')}`;

  for (let attempt = 0; attempt < 10; attempt += 1) {
    let suffix = '';
    try {
      if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
        suffix = crypto.randomUUID().replace(/-/g, '').slice(0, 6).toUpperCase();
      } else if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
        const bytes = new Uint8Array(3);
        crypto.getRandomValues(bytes);
        suffix = Array.from(bytes, (b) => b.toString(16).padStart(2, '0'))
          .join('')
          .toUpperCase();
      }
    } catch {
      suffix = '';
    }

    if (!suffix) {
      suffix = `${Date.now().toString(36).slice(-4)}${Math.floor(Math.random() * 1296)
        .toString(36)
        .padStart(2, '0')}`.toUpperCase();
    }

    const candidate = `INS-${datePart}-${suffix}`;
    if (!existingIds || !existingIds.has(candidate)) {
      return candidate;
    }
  }

  return `INS-${datePart}-${Date.now().toString(36).toUpperCase()}`;
}

export function createInspectionFromAnalysis(
  analysis: AnalysisResponseLike,
  selectedProduce: string,
  providedId?: string,
  now: Date = new Date(),
): InspectionRecord | null {
  if (!analysis || analysis.ai_available === false || analysis.success === false) {
    return null;
  }

  const score = clampNumber(analysis.quality_score, 0, 100);
  const grade = normalizeGrade(analysis.grade);
  if (score === undefined || !grade) {
    return null;
  }

  const produceName = normalizeProduceLabel(analysis.produce || selectedProduce || 'Produce');
  const existingIds = new Set(getAllInspections().map((item) => item.id));
  const id = providedId?.trim() || generateInspectionId(existingIds);

  const freshnessStage =
    typeof analysis.ripeness?.stage === 'string' && analysis.ripeness.stage.trim()
      ? analysis.ripeness.stage.trim()
      : undefined;
  const freshnessConfidence = clampNumber(analysis.ripeness?.confidence, 0, 1);
  const totalDefectArea = clampNumber(analysis.total_defect_area_percent, 0, 100);
  const modelConfidence = clampNumber(analysis.model_confidence, 0, 1);

  return validateInspectionRecord({
    id,
    produce: produceName,
    date: formatLocalDate(now),
    timestamp: now.toISOString(),
    quality_score: Math.round(score),
    grade,
    freshness_stage: freshnessStage,
    freshness_confidence: freshnessConfidence,
    defects: sanitizeDefects(analysis.defects),
    total_defect_area_percent: totalDefectArea,
    recommendation: analysis.recommendation || 'No recommendation provided.',
    explanation: analysis.explanation,
    model_confidence: modelConfidence,
    provider: analysis.provider || 'unknown',
    model: analysis.model,
    model_version: sanitizeModelVersion(analysis.model_version),
  });
}

function sortNewestFirst(records: InspectionRecord[]): InspectionRecord[] {
  return [...records].sort((a, b) => {
    const timeA = Date.parse(a.timestamp);
    const timeB = Date.parse(b.timestamp);
    if (Number.isFinite(timeA) && Number.isFinite(timeB) && timeB !== timeA) {
      return timeB - timeA;
    }
    return b.id.localeCompare(a.id);
  });
}

export function getAllInspections(): InspectionRecord[] {
  const storage = getStorage();
  if (!storage) return [];

  try {
    const raw = storage.getItem(INSPECTIONS_STORAGE_KEY);
    if (!raw) return [];

    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    const seenIds = new Set<string>();
    const validRecords: InspectionRecord[] = [];
    for (const entry of parsed) {
      const validated = validateInspectionRecord(entry);
      if (validated && !seenIds.has(validated.id)) {
        seenIds.add(validated.id);
        validRecords.push(validated);
      }
    }

    return sortNewestFirst(validRecords);
  } catch {
    return [];
  }
}

export function getInspectionById(id: string): InspectionRecord | null {
  const target = id.trim();
  if (!target) return null;
  return getAllInspections().find((record) => record.id === target) || null;
}

export function saveInspection(input: InspectionRecord): SaveInspectionResult {
  const validated = validateInspectionRecord(input);
  if (!validated) {
    return {
      saved: false,
      duplicate: false,
      record: null,
      error: 'Inspection record is incomplete or invalid.',
    };
  }

  const storage = getStorage();
  if (!storage) {
    return {
      saved: false,
      duplicate: false,
      record: null,
      error: 'Browser localStorage is unavailable.',
    };
  }

  const existing = getAllInspections();
  const duplicateRecord = existing.find((item) => item.id === validated.id);
  if (duplicateRecord) {
    return {
      saved: false,
      duplicate: true,
      record: duplicateRecord,
    };
  }

  const next = sortNewestFirst([validated, ...existing]);
  try {
    storage.setItem(INSPECTIONS_STORAGE_KEY, JSON.stringify(next));
    dispatchInspectionsUpdated();
    return {
      saved: true,
      duplicate: false,
      record: validated,
    };
  } catch {
    return {
      saved: false,
      duplicate: false,
      record: null,
      error: 'Could not save inspection because browser storage is full or restricted.',
    };
  }
}

export function deleteInspection(id: string): boolean {
  const target = id.trim();
  if (!target) return false;

  const storage = getStorage();
  if (!storage) return false;

  const existing = getAllInspections();
  const filtered = existing.filter((record) => record.id !== target);
  if (filtered.length === existing.length) return false;

  try {
    storage.setItem(INSPECTIONS_STORAGE_KEY, JSON.stringify(filtered));
    dispatchInspectionsUpdated();
    return true;
  } catch {
    return false;
  }
}

export function clearInspections(): boolean {
  const storage = getStorage();
  if (!storage) return false;

  try {
    storage.removeItem(INSPECTIONS_STORAGE_KEY);
    dispatchInspectionsUpdated();
    return true;
  } catch {
    return false;
  }
}

function formatShortCalendarDate(date: Date): string {
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return `${months[date.getMonth()]} ${date.getDate()}`;
}

function formatDefectDisplayName(normalizedKey: string): string {
  return normalizedKey
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

export function calculateInspectionStats(
  inspections: InspectionRecord[] = getAllInspections(),
  now: Date = new Date(),
): InspectionStats {
  const gradeDistribution: Record<QualityGrade, number> = {
    A: 0,
    B: 0,
    C: 0,
    D: 0,
    Reject: 0,
  };
  const defectCounts: Record<string, number> = {};
  const byDate = new Map<string, { scoreSum: number; count: number }>();

  const todayStr = formatLocalDate(now);
  let scoreSum = 0;
  let validScoreCount = 0;
  let totalDefects = 0;
  let inspectionsToday = 0;

  for (const item of inspections) {
    if (!item || typeof item !== 'object') continue;

    if (typeof item.quality_score === 'number' && Number.isFinite(item.quality_score)) {
      scoreSum += item.quality_score;
      validScoreCount += 1;
    }

    if (VALID_GRADES.has(item.grade)) {
      gradeDistribution[item.grade] += 1;
    }

    if (item.date === todayStr) {
      inspectionsToday += 1;
    }

    if (Array.isArray(item.defects)) {
      for (const defect of item.defects) {
        if (!defect || typeof defect.type !== 'string') continue;
        const label = defect.type.trim().toLowerCase().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ');
        if (label) {
          defectCounts[label] = (defectCounts[label] || 0) + 1;
          totalDefects += 1;
        }
      }
    }

    if (typeof item.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(item.date)) {
      const dayBucket = byDate.get(item.date) || { scoreSum: 0, count: 0 };
      if (typeof item.quality_score === 'number' && Number.isFinite(item.quality_score)) {
        dayBucket.scoreSum += item.quality_score;
      }
      dayBucket.count += 1;
      byDate.set(item.date, dayBucket);
    }
  }

  const totalInspected = inspections.length;
  const averageScore =
    validScoreCount > 0 ? Math.round((scoreSum / validScoreCount) * 10) / 10 : 0;
  const rejectionCount = gradeDistribution.Reject;
  const rejectionRate =
    totalInspected > 0 ? Math.round((rejectionCount / totalInspected) * 1000) / 10 : 0;

  const topDefects: DefectFrequencyItem[] = Object.entries(defectCounts)
    .map(([key, count]) => ({
      key,
      name: formatDefectDisplayName(key),
      count,
    }))
    .sort((a, b) => (b.count !== a.count ? b.count - a.count : a.name.localeCompare(b.name)));

  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const sevenDayTrend: DailyTrendPoint[] = [];
  for (let offset = 6; offset >= 0; offset -= 1) {
    const day = new Date(startOfToday);
    day.setDate(startOfToday.getDate() - offset);
    const dateKey = formatLocalDate(day);
    const bucket = byDate.get(dateKey);
    sevenDayTrend.push({
      date: dateKey,
      label: formatShortCalendarDate(day),
      count: bucket ? bucket.count : 0,
      averageScore:
        bucket && bucket.count > 0
          ? Math.round((bucket.scoreSum / bucket.count) * 10) / 10
          : null,
    });
  }

  const recentTrend = Array.from(byDate.entries())
    .sort(([dateA], [dateB]) => dateA.localeCompare(dateB))
    .slice(-7)
    .map(([date, bucket]) => ({
      date,
      averageScore: Math.round((bucket.scoreSum / bucket.count) * 10) / 10,
      count: bucket.count,
    }));

  return {
    totalInspected,
    inspectionsToday,
    averageScore,
    gradeDistribution,
    gradeACount: gradeDistribution.A,
    gradeBCount: gradeDistribution.B,
    gradeCCount: gradeDistribution.C,
    gradeDCount: gradeDistribution.D,
    rejectionCount,
    rejectionRate,
    defectCounts,
    topDefects,
    totalDefects,
    sevenDayTrend,
    recentTrend,
  };
}

export function filterInspections(
  inspections: InspectionRecord[],
  filters: InspectionFilterOptions,
  now: Date = new Date(),
): InspectionRecord[] {
  const search = (filters.search || '').trim().toLowerCase();
  const grade = (filters.grade || 'all').trim();
  const dateRange = filters.dateRange || 'all';

  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const todayStr = formatLocalDate(now);

  return inspections.filter((item) => {
    if (search) {
      const matchesId = item.id.toLowerCase().includes(search);
      const matchesProduce = item.produce.toLowerCase().includes(search);
      if (!matchesId && !matchesProduce) return false;
    }

    if (grade !== 'all' && item.grade !== grade) {
      return false;
    }

    if (dateRange !== 'all') {
      if (dateRange === 'today') {
        if (item.date !== todayStr) return false;
      } else {
        const daysWindow = dateRange === '7d' ? 7 : 30;
        const cutoff = new Date(startOfToday);
        cutoff.setDate(cutoff.getDate() - (daysWindow - 1));

        const parsedItemDate = new Date(`${item.date}T00:00:00`);
        if (Number.isNaN(parsedItemDate.getTime()) || parsedItemDate < cutoff) {
          return false;
        }
      }
    }

    return true;
  });
}

function escapeCsvCell(value: string | number | undefined | null): string {
  const str = value === undefined || value === null ? '' : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatProviderDisplay(
  provider?: string,
  model?: string,
  modelVersion?: InspectionModelVersion,
): string {
  const normalized = (provider || '').trim().toLowerCase();
  if (normalized === 'groq') {
    return model ? `Groq (${model})` : 'Groq Vision';
  }
  if (normalized === 'gemini') {
    return model ? `Gemini (${model})` : 'Gemini Vision';
  }
  if (normalized === 'ml') {
    const versions = [modelVersion?.freshness, modelVersion?.defects]
      .filter(Boolean)
      .join(' / ');
    if (versions) return `Custom ML Pipeline (${versions})`;
    return model ? `Custom ML (${model})` : 'Custom ML Pipeline';
  }
  if (model) return model;
  if (normalized && normalized !== 'unknown') {
    return normalized.charAt(0).toUpperCase() + normalized.slice(1);
  }
  return 'Unknown';
}

export function exportInspectionsToCsv(inspections: InspectionRecord[]): string {
  const headers = [
    'Inspection ID',
    'Produce Type',
    'Date',
    'Timestamp',
    'Quality Score',
    'Grade',
    'Freshness Stage',
    'Defect Count',
    'Detected Defects',
    'Total Defect Area (%)',
    'Recommendation',
    'Analysis Provider',
    'Model',
  ];

  const rows = inspections.map((item) => {
    const defectSummary =
      item.defects.length > 0
        ? item.defects
            .map((d) => {
              const area =
                typeof d.affected_area_percent === 'number'
                  ? `, ${d.affected_area_percent.toFixed(1)}%`
                  : '';
              return `${d.type.replace(/_/g, ' ')} (${d.severity}${area})`;
            })
            .join('; ')
        : 'None';

    const modelSummary =
      item.model ||
      [item.model_version?.freshness, item.model_version?.defects]
        .filter(Boolean)
        .join(' / ') ||
      '';

    return [
      escapeCsvCell(item.id),
      escapeCsvCell(item.produce),
      escapeCsvCell(item.date),
      escapeCsvCell(item.timestamp),
      escapeCsvCell(item.quality_score),
      escapeCsvCell(item.grade),
      escapeCsvCell(item.freshness_stage || ''),
      escapeCsvCell(item.defects.length),
      escapeCsvCell(defectSummary),
      escapeCsvCell(
        typeof item.total_defect_area_percent === 'number'
          ? item.total_defect_area_percent.toFixed(1)
          : '',
      ),
      escapeCsvCell(item.recommendation),
      escapeCsvCell(item.provider),
      escapeCsvCell(modelSummary),
    ].join(',');
  });

  return [headers.join(','), ...rows].join('\r\n');
}

export function downloadCsvFile(filename: string, csvContent: string): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') return;

  const blob = new Blob([`\uFEFF${csvContent}`], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function subscribeToInspections(listener: () => void): () => void {
  if (typeof window === 'undefined' || typeof window.addEventListener !== 'function') {
    return () => {};
  }

  const handleStorage = (event: StorageEvent) => {
    if (event.key === null || event.key === INSPECTIONS_STORAGE_KEY) {
      listener();
    }
  };

  window.addEventListener(INSPECTIONS_UPDATED_EVENT, listener);
  window.addEventListener('storage', handleStorage);

  return () => {
    window.removeEventListener(INSPECTIONS_UPDATED_EVENT, listener);
    window.removeEventListener('storage', handleStorage);
  };
}
