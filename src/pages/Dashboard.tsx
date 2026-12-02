import { useState, useEffect, useMemo, useCallback } from 'react';
import type { ReactNode } from 'react';
import { Link } from 'react-router-dom';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  ComposedChart,
  Line,
} from 'recharts';
import {
  Search,
  Download,
  Camera,
  ArrowRight,
  ClipboardList,
  CheckCircle,
  AlertTriangle,
  BarChart3,
  PieChart as PieChartIcon,
  Calendar,
  X,
} from 'lucide-react';
import {
  calculateInspectionStats,
  downloadCsvFile,
  exportInspectionsToCsv,
  getAllInspections,
  subscribeToInspections,
  type DailyTrendPoint,
  type InspectionRecord,
  type QualityGrade,
} from '../lib/inspectionStorage';

const RECENT_LIMIT = 8;
const MAX_DEFECT_BARS = 8;

const GRADE_META: Array<{
  grade: QualityGrade;
  label: string;
  color: string;
  badgeClass: string;
  cardAccentClass: string;
}> = [
  {
    grade: 'A',
    label: 'Grade A',
    color: '#10b981',
    badgeClass: 'bg-emerald-100 text-emerald-800',
    cardAccentClass: 'border-l-emerald-500',
  },
  {
    grade: 'B',
    label: 'Grade B',
    color: '#3b82f6',
    badgeClass: 'bg-blue-100 text-blue-800',
    cardAccentClass: 'border-l-blue-500',
  },
  {
    grade: 'C',
    label: 'Grade C',
    color: '#f59e0b',
    badgeClass: 'bg-amber-100 text-amber-800',
    cardAccentClass: 'border-l-amber-500',
  },
  {
    grade: 'D',
    label: 'Grade D',
    color: '#f97316',
    badgeClass: 'bg-orange-100 text-orange-800',
    cardAccentClass: 'border-l-orange-500',
  },
  {
    grade: 'Reject',
    label: 'Reject',
    color: '#dc2626',
    badgeClass: 'bg-red-100 text-red-800',
    cardAccentClass: 'border-l-red-600',
  },
];

function getGradeBadgeClass(grade: QualityGrade): string {
  const match = GRADE_META.find((item) => item.grade === grade);
  return match ? match.badgeClass : 'bg-slate-100 text-slate-700';
}

function formatSharePercent(count: number, total: number): string {
  if (total <= 0) return '0.0%';
  return `${((count / total) * 100).toFixed(1)}%`;
}

function getLocalTodayFilenameDate(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, '0');
  const d = String(now.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

interface TrendTooltipProps {
  active?: boolean;
  payload?: Array<{
    payload?: DailyTrendPoint;
  }>;
}

function SevenDayTooltip({ active, payload }: TrendTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const point = payload[0]?.payload;
  if (!point) return null;

  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-md px-3 py-2 text-xs text-slate-700">
      <div className="font-bold text-slate-900 mb-1">
        {point.label} ({point.date})
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-slate-500">Inspections:</span>
        <span className="font-semibold text-slate-900">{point.count}</span>
      </div>
      <div className="flex items-center justify-between gap-4 mt-0.5">
        <span className="text-slate-500">Avg Quality Score:</span>
        <span className="font-semibold text-emerald-700">
          {point.averageScore !== null ? `${point.averageScore.toFixed(1)} / 100` : 'No data'}
        </span>
      </div>
    </div>
  );
}

interface PieTooltipProps {
  active?: boolean;
  total: number;
  payload?: Array<{
    name?: string;
    value?: number;
  }>;
}

function GradePieTooltip({ active, payload, total }: PieTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const entry = payload[0];
  const value = typeof entry?.value === 'number' ? entry.value : 0;

  return (
    <div className="bg-white border border-slate-200 rounded-lg shadow-md px-3 py-2 text-xs text-slate-700">
      <div className="font-bold text-slate-900">{entry?.name}</div>
      <div className="mt-0.5">
        <span className="font-semibold text-slate-900">{value}</span>{' '}
        {value === 1 ? 'inspection' : 'inspections'} ({formatSharePercent(value, total)})
      </div>
    </div>
  );
}

export default function Dashboard() {
  const [inspections, setInspections] = useState<InspectionRecord[]>(() => getAllInspections());
  const [recentSearch, setRecentSearch] = useState('');

  const refreshInspections = useCallback(() => {
    setInspections(getAllInspections());
  }, []);

  useEffect(() => {
    refreshInspections();
    return subscribeToInspections(refreshInspections);
  }, [refreshInspections]);

  const stats = useMemo(() => calculateInspectionStats(inspections), [inspections]);

  const gradeSeries = useMemo(
    () =>
      GRADE_META.map((meta) => ({
        grade: meta.grade,
        name: meta.label,
        value: stats.gradeDistribution[meta.grade],
        color: meta.color,
      })),
    [stats.gradeDistribution],
  );

  const nonZeroGradeSlices = useMemo(
    () => gradeSeries.filter((slice) => slice.value > 0),
    [gradeSeries],
  );

  const hasSevenDayActivity = useMemo(
    () => stats.sevenDayTrend.some((day) => day.count > 0),
    [stats.sevenDayTrend],
  );

  const defectChartData = useMemo(
    () =>
      stats.topDefects.slice(0, MAX_DEFECT_BARS).map((item) => ({
        name: item.name,
        occurrences: item.count,
      })),
    [stats.topDefects],
  );

  const recentInspections = useMemo(() => {
    const query = recentSearch.trim().toLowerCase();
    const matching = query
      ? inspections.filter(
          (item) =>
            item.id.toLowerCase().includes(query) ||
            item.produce.toLowerCase().includes(query) ||
            item.grade.toLowerCase().includes(query),
        )
      : inspections;

    return matching.slice(0, RECENT_LIMIT);
  }, [inspections, recentSearch]);

  const handleExportReport = () => {
    if (inspections.length === 0) return;
    const csv = exportInspectionsToCsv(inspections);
    downloadCsvFile(`agrigrade-dashboard-report-${getLocalTodayFilenameDate()}.csv`, csv);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 py-8">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-8 gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Batch Inspection Dashboard</h1>
          <p className="text-slate-500">
            Real-time analytics calculated from your saved produce inspections
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            onClick={handleExportReport}
            disabled={inspections.length === 0}
            className="px-4 py-2 bg-white border border-slate-200 text-slate-700 rounded-lg hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2 text-sm font-medium transition-colors"
          >
            <Download className="w-4 h-4" /> Export Report
          </button>
          <Link
            to="/grade"
            className="px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg flex items-center gap-2 text-sm font-medium transition-colors shadow-sm"
          >
            <Camera className="w-4 h-4" /> Grade Produce
          </Link>
        </div>
      </div>

      {/* Primary Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6 mb-6">
        <MetricCard
          title="Total Inspected"
          value={stats.totalInspected.toLocaleString()}
          subtitle={`${stats.inspectionsToday} completed today`}
          icon={<ClipboardList className="w-5 h-5 text-emerald-600" />}
        />
        <MetricCard
          title="Average Quality Score"
          value={stats.totalInspected > 0 ? stats.averageScore.toFixed(1) : '—'}
          subtitle={
            stats.totalInspected > 0
              ? `Out of 100 (${stats.totalInspected} ${stats.totalInspected === 1 ? 'record' : 'records'})`
              : 'No inspections recorded yet'
          }
          icon={<CheckCircle className="w-5 h-5 text-blue-600" />}
        />
        <MetricCard
          title="Rejection Rate"
          value={`${stats.rejectionRate.toFixed(1)}%`}
          subtitle={`${stats.rejectionCount} rejected ${stats.rejectionCount === 1 ? 'item' : 'items'}`}
          icon={<AlertTriangle className="w-5 h-5 text-red-600" />}
        />
        <MetricCard
          title="Detected Defects"
          value={stats.totalDefects.toLocaleString()}
          subtitle={
            stats.topDefects.length > 0
              ? `Most common: ${stats.topDefects[0].name} (${stats.topDefects[0].count})`
              : 'No defects recorded'
          }
          icon={<BarChart3 className="w-5 h-5 text-amber-600" />}
        />
      </div>

      {/* Grade Breakdown Strip (A, B, C, D, Reject) */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-8">
        {GRADE_META.map((meta) => {
          const count = stats.gradeDistribution[meta.grade];
          return (
            <div
              key={meta.grade}
              className={`bg-white rounded-xl px-4 py-3 border border-slate-100 border-l-4 ${meta.cardAccentClass} shadow-sm flex items-center justify-between`}
            >
              <div>
                <div className="text-xs font-medium text-slate-500">{meta.label}</div>
                <div className="text-xl font-bold text-slate-900 mt-0.5">{count}</div>
              </div>
              <span className="text-xs font-semibold text-slate-500">
                {formatSharePercent(count, stats.totalInspected)}
              </span>
            </div>
          );
        })}
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
        {/* Grade Distribution Pie Chart */}
        <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 lg:col-span-1 flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-slate-800">Quality Grade Distribution</h3>
            <span className="text-xs text-slate-400">{stats.totalInspected} total</span>
          </div>

          {stats.totalInspected === 0 ? (
            <div className="h-64 flex flex-col items-center justify-center text-center px-4">
              <div className="w-12 h-12 rounded-full bg-slate-50 text-slate-400 flex items-center justify-center mb-3">
                <PieChartIcon className="w-6 h-6" />
              </div>
              <p className="text-sm font-medium text-slate-700">No grade data yet</p>
              <p className="text-xs text-slate-400 mt-1">
                Completed inspections will appear here by grade.
              </p>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={nonZeroGradeSlices}
                    cx="50%"
                    cy="50%"
                    innerRadius={58}
                    outerRadius={82}
                    paddingAngle={nonZeroGradeSlices.length > 1 ? 4 : 0}
                    dataKey="value"
                    nameKey="name"
                  >
                    {nonZeroGradeSlices.map((entry) => (
                      <Cell key={entry.grade} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip content={<GradePieTooltip total={stats.totalInspected} />} />
                </PieChart>
              </ResponsiveContainer>
            </div>
          )}

          <div className="flex flex-wrap justify-center gap-x-4 gap-y-2 mt-4 pt-3 border-t border-slate-100">
            {gradeSeries.map((entry) => (
              <div key={entry.grade} className="flex items-center gap-1.5 text-xs">
                <span
                  className="w-2.5 h-2.5 rounded-full flex-shrink-0"
                  style={{ backgroundColor: entry.color }}
                />
                <span className="text-slate-600">
                  {entry.name}: <strong className="text-slate-800">{entry.value}</strong>
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* 7-Day Inspection Analytics */}
        <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 lg:col-span-2 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h3 className="font-bold text-slate-800">
                7-Day Inspection Volume & Quality Score
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Daily inspection count and average quality score (days with no inspections omit score)
              </p>
            </div>
            <div className="flex items-center gap-4 text-xs text-slate-600">
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-3 rounded-sm bg-blue-200 inline-block" />
                Inspections
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-0.5 bg-emerald-500 inline-block" />
                Avg Score
              </span>
            </div>
          </div>

          {!hasSevenDayActivity ? (
            <div className="h-64 flex flex-col items-center justify-center text-center px-4">
              <div className="w-12 h-12 rounded-full bg-slate-50 text-slate-400 flex items-center justify-center mb-3">
                <Calendar className="w-6 h-6" />
              </div>
              <p className="text-sm font-medium text-slate-700">
                No inspections recorded in the last 7 days
              </p>
              <p className="text-xs text-slate-400 mt-1">
                Grade produce to populate daily inspection counts and average scores.
              </p>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={stats.sevenDayTrend}
                  margin={{ top: 8, right: 12, left: 0, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#e2e8f0" />
                  <XAxis
                    dataKey="label"
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#64748b', fontSize: 12 }}
                  />
                  <YAxis
                    yAxisId="score"
                    domain={[0, 100]}
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#64748b', fontSize: 12 }}
                    width={36}
                  />
                  <YAxis
                    yAxisId="count"
                    orientation="right"
                    allowDecimals={false}
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#94a3b8', fontSize: 12 }}
                    width={32}
                  />
                  <Tooltip content={<SevenDayTooltip />} />
                  <Bar
                    yAxisId="count"
                    dataKey="count"
                    name="Inspections"
                    fill="#bfdbfe"
                    radius={[4, 4, 0, 0]}
                    barSize={26}
                  />
                  <Line
                    yAxisId="score"
                    type="monotone"
                    dataKey="averageScore"
                    name="Avg Score"
                    stroke="#10b981"
                    strokeWidth={3}
                    connectNulls={false}
                    dot={{ r: 4, fill: '#10b981', strokeWidth: 2, stroke: '#fff' }}
                    activeDot={{ r: 6 }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Row: Recent Inspections + Common Defects */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
        {/* Recent Inspections Table */}
        <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 lg:col-span-2">
          <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-6 gap-3">
            <div>
              <h3 className="font-bold text-slate-800">Recent Inspections</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Showing latest {Math.min(RECENT_LIMIT, inspections.length)} saved inspections
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 w-full sm:w-auto">
              {inspections.length > 0 && (
                <div className="relative flex-grow sm:flex-grow-0">
                  <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                  <input
                    type="text"
                    value={recentSearch}
                    onChange={(e) => setRecentSearch(e.target.value)}
                    placeholder="Filter recent..."
                    aria-label="Filter recent inspections"
                    className="pl-9 pr-7 py-1.5 text-sm border border-slate-200 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 w-full sm:w-44"
                  />
                  {recentSearch && (
                    <button
                      type="button"
                      onClick={() => setRecentSearch('')}
                      aria-label="Clear search"
                      className="absolute right-2 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
              )}
              <Link
                to="/history"
                className="px-3 py-1.5 text-xs font-semibold text-emerald-700 bg-emerald-50 hover:bg-emerald-100 rounded-lg inline-flex items-center gap-1 transition-colors"
              >
                View History <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            </div>
          </div>

          {inspections.length === 0 ? (
            <div className="py-12 px-4 text-center">
              <div className="w-12 h-12 rounded-full bg-emerald-50 text-emerald-600 flex items-center justify-center mx-auto mb-3">
                <ClipboardList className="w-6 h-6" />
              </div>
              <h4 className="text-sm font-bold text-slate-900 mb-1">No inspections yet</h4>
              <p className="text-xs text-slate-500 max-w-sm mx-auto mb-5">
                Start grading produce images to populate your dashboard metrics, charts, and recent
                inspections table.
              </p>
              <Link
                to="/grade"
                className="inline-flex items-center gap-2 px-4 py-2 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg text-xs font-semibold transition-colors"
              >
                <Camera className="w-3.5 h-3.5" /> Grade Produce
              </Link>
            </div>
          ) : recentInspections.length === 0 ? (
            <div className="py-12 px-4 text-center text-sm text-slate-500">
              No recent inspections match "{recentSearch}".
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs text-slate-500 uppercase bg-slate-50">
                  <tr>
                    <th className="px-4 py-3 rounded-tl-lg">Inspection ID</th>
                    <th className="px-4 py-3">Produce</th>
                    <th className="px-4 py-3">Date</th>
                    <th className="px-4 py-3 text-center">Score</th>
                    <th className="px-4 py-3">Grade</th>
                    <th className="px-4 py-3 text-center rounded-tr-lg">Defects</th>
                  </tr>
                </thead>
                <tbody>
                  {recentInspections.map((row) => {
                    const defectCount = Array.isArray(row.defects) ? row.defects.length : 0;
                    return (
                      <tr
                        key={row.id}
                        className="border-b border-slate-50 hover:bg-slate-50/70 transition-colors"
                      >
                        <td className="px-4 py-3 font-mono text-xs font-semibold text-slate-900">
                          {row.id}
                        </td>
                        <td className="px-4 py-3 font-medium text-slate-700">{row.produce}</td>
                        <td className="px-4 py-3 text-slate-500">{row.date}</td>
                        <td className="px-4 py-3 text-center font-semibold text-slate-900">
                          {row.quality_score}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`px-2 py-1 rounded-md text-xs font-bold inline-block min-w-[52px] text-center ${getGradeBadgeClass(
                              row.grade,
                            )}`}
                          >
                            {row.grade}
                          </span>
                        </td>
                        <td className="px-4 py-3 text-center">
                          <span
                            className={`inline-flex items-center justify-center w-6 h-6 rounded-full text-xs font-medium ${
                              defectCount === 0
                                ? 'bg-emerald-100 text-emerald-700'
                                : 'bg-amber-100 text-amber-700'
                            }`}
                          >
                            {defectCount}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Common Defects Bar Chart */}
        <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100 lg:col-span-1 flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <h3 className="font-bold text-slate-800">Common Defects</h3>
            <span className="text-xs text-slate-400">
              {stats.totalDefects} {stats.totalDefects === 1 ? 'occurrence' : 'occurrences'}
            </span>
          </div>

          {defectChartData.length === 0 ? (
            <div className="h-64 flex flex-col items-center justify-center text-center px-4">
              <div className="w-12 h-12 rounded-full bg-slate-50 text-slate-400 flex items-center justify-center mb-3">
                {inspections.length > 0 ? (
                  <CheckCircle className="w-6 h-6 text-emerald-500" />
                ) : (
                  <BarChart3 className="w-6 h-6" />
                )}
              </div>
              <p className="text-sm font-medium text-slate-700">
                {inspections.length > 0 ? 'No defects detected' : 'No defect data yet'}
              </p>
              <p className="text-xs text-slate-400 mt-1">
                {inspections.length > 0
                  ? 'All saved inspections reported clean produce surfaces.'
                  : 'Defect frequencies will populate as inspections are recorded.'}
              </p>
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={defectChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 4, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    allowDecimals={false}
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#64748b', fontSize: 12 }}
                  />
                  <YAxis
                    dataKey="name"
                    type="category"
                    axisLine={false}
                    tickLine={false}
                    tick={{ fill: '#475569', fontSize: 12 }}
                    width={96}
                  />
                  <Tooltip
                    cursor={{ fill: '#f8fafc' }}
                    formatter={(value) => [
                      `${value} ${Number(value) === 1 ? 'occurrence' : 'occurrences'}`,
                      'Detected',
                    ]}
                    contentStyle={{
                      borderRadius: '8px',
                      border: '1px solid #e2e8f0',
                      boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="occurrences" fill="#f59e0b" radius={[0, 4, 4, 0]} barSize={20} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function MetricCard({
  title,
  value,
  subtitle,
  icon,
}: {
  title: string;
  value: string;
  subtitle: string;
  icon: ReactNode;
}) {
  return (
    <div className="bg-white p-6 rounded-2xl shadow-sm border border-slate-100">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-medium text-slate-500">{title}</h3>
        <div className="w-9 h-9 rounded-lg bg-slate-50 flex items-center justify-center">{icon}</div>
      </div>
      <div className="text-3xl font-bold text-slate-900">{value}</div>
      <p className="text-xs text-slate-500 mt-1.5 truncate" title={subtitle}>
        {subtitle}
      </p>
    </div>
  );
}
