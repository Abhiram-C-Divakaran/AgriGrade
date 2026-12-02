import { useState, useEffect, useMemo, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  Search,
  Download,
  Trash2,
  Eye,
  X,
  RotateCcw,
  ClipboardList,
  Camera,
  CheckCircle,
  AlertCircle,
  AlertTriangle,
  Cpu,
  Calendar,
} from 'lucide-react';
import {
  clearInspections,
  deleteInspection,
  downloadCsvFile,
  exportInspectionsToCsv,
  filterInspections,
  formatProviderDisplay,
  getAllInspections,
  subscribeToInspections,
  type DateFilterRange,
  type InspectionRecord,
  type QualityGrade,
} from '../lib/inspectionStorage';

const PAGE_SIZE = 10;

function getGradeBadgeClasses(grade: QualityGrade): string {
  switch (grade) {
    case 'A':
      return 'bg-emerald-100 text-emerald-800';
    case 'B':
      return 'bg-blue-100 text-blue-800';
    case 'C':
      return 'bg-amber-100 text-amber-800';
    case 'D':
      return 'bg-orange-100 text-orange-800';
    case 'Reject':
    default:
      return 'bg-red-100 text-red-800';
  }
}

function getGradeTextColor(grade: QualityGrade): string {
  switch (grade) {
    case 'A':
      return 'text-emerald-600';
    case 'B':
      return 'text-blue-600';
    case 'C':
      return 'text-amber-500';
    case 'D':
      return 'text-orange-600';
    case 'Reject':
    default:
      return 'text-red-600';
  }
}

function formatDateTime(timestamp: string, fallbackDate: string): string {
  const parsed = new Date(timestamp);
  if (Number.isNaN(parsed.getTime())) {
    return fallbackDate;
  }
  return parsed.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatTimeOnly(timestamp: string): string | null {
  const parsed = new Date(timestamp);
  if (Number.isNaN(parsed.getTime())) return null;
  return parsed.toLocaleTimeString(undefined, {
    hour: '2-digit',
    minute: '2-digit',
  });
}

export default function History() {
  const [inspections, setInspections] = useState<InspectionRecord[]>(() => getAllInspections());
  const [searchQuery, setSearchQuery] = useState('');
  const [gradeFilter, setGradeFilter] = useState<string>('all');
  const [dateFilter, setDateFilter] = useState<DateFilterRange>('all');
  const [currentPage, setCurrentPage] = useState(1);

  const [selectedRecord, setSelectedRecord] = useState<InspectionRecord | null>(null);
  const [pendingDelete, setPendingDelete] = useState<
    { mode: 'single'; record: InspectionRecord } | { mode: 'all' } | null
  >(null);

  const refreshInspections = useCallback(() => {
    const latest = getAllInspections();
    setInspections(latest);
    setSelectedRecord((prev) =>
      prev ? latest.find((item) => item.id === prev.id) || null : null,
    );
  }, []);

  useEffect(() => {
    refreshInspections();
    return subscribeToInspections(refreshInspections);
  }, [refreshInspections]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (pendingDelete) {
          setPendingDelete(null);
        } else if (selectedRecord) {
          setSelectedRecord(null);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [pendingDelete, selectedRecord]);

  const filteredInspections = useMemo(
    () =>
      filterInspections(inspections, {
        search: searchQuery,
        grade: gradeFilter,
        dateRange: dateFilter,
      }),
    [inspections, searchQuery, gradeFilter, dateFilter],
  );

  const hasActiveFilters =
    searchQuery.trim() !== '' || gradeFilter !== 'all' || dateFilter !== 'all';

  const totalPages = Math.max(1, Math.ceil(filteredInspections.length / PAGE_SIZE));
  const safePage = Math.min(currentPage, totalPages);

  useEffect(() => {
    setCurrentPage(1);
  }, [searchQuery, gradeFilter, dateFilter]);

  useEffect(() => {
    if (currentPage > totalPages) {
      setCurrentPage(totalPages);
    }
  }, [currentPage, totalPages]);

  const paginatedInspections = useMemo(() => {
    const startIndex = (safePage - 1) * PAGE_SIZE;
    return filteredInspections.slice(startIndex, startIndex + PAGE_SIZE);
  }, [filteredInspections, safePage]);

  const handleResetFilters = () => {
    setSearchQuery('');
    setGradeFilter('all');
    setDateFilter('all');
  };

  const handleExportCsv = () => {
    if (filteredInspections.length === 0) return;
    const csv = exportInspectionsToCsv(filteredInspections);
    const today = new Date().toISOString().split('T')[0];
    const suffix = hasActiveFilters ? 'filtered' : 'all';
    downloadCsvFile(`agrigrade-inspections-${suffix}-${today}.csv`, csv);
  };

  const handleExportSingleCsv = (record: InspectionRecord) => {
    const csv = exportInspectionsToCsv([record]);
    downloadCsvFile(`agrigrade-${record.id.toLowerCase()}.csv`, csv);
  };

  const handleConfirmDelete = () => {
    if (!pendingDelete) return;

    if (pendingDelete.mode === 'single') {
      deleteInspection(pendingDelete.record.id);
      if (selectedRecord?.id === pendingDelete.record.id) {
        setSelectedRecord(null);
      }
    } else {
      clearInspections();
      setSelectedRecord(null);
    }

    setPendingDelete(null);
    refreshInspections();
  };

  const showingStart = filteredInspections.length === 0 ? 0 : (safePage - 1) * PAGE_SIZE + 1;
  const showingEnd = Math.min(safePage * PAGE_SIZE, filteredInspections.length);

  return (
    <div className="max-w-7xl mx-auto px-4 py-8">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-8 gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Inspection History</h1>
          <p className="text-slate-500">
            View and manage saved produce grading reports ({inspections.length} total)
          </p>
        </div>
        <div className="flex flex-wrap gap-3">
          {inspections.length > 0 && (
            <button
              type="button"
              onClick={() => setPendingDelete({ mode: 'all' })}
              className="px-4 py-2 bg-white border border-red-200 text-red-700 rounded-lg hover:bg-red-50 flex items-center gap-2 font-medium text-sm transition-colors"
            >
              <Trash2 className="w-4 h-4" /> Clear History
            </button>
          )}
          <button
            type="button"
            onClick={handleExportCsv}
            disabled={filteredInspections.length === 0}
            className="px-4 py-2 bg-white border border-slate-200 text-slate-700 rounded-lg hover:bg-slate-50 disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2 font-medium text-sm transition-colors"
          >
            <Download className="w-4 h-4" />
            {hasActiveFilters ? 'Export Filtered CSV' : 'Export CSV'}
          </button>
          <Link
            to="/grade"
            className="px-4 py-2 bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 flex items-center gap-2 font-medium text-sm transition-colors shadow-sm"
          >
            <Camera className="w-4 h-4" /> New Inspection
          </Link>
        </div>
      </div>

      <div className="bg-white rounded-2xl shadow-sm border border-slate-100 overflow-hidden">
        {/* Search & Filter Bar */}
        <div className="p-4 border-b border-slate-100 bg-slate-50/50 flex flex-wrap gap-4 items-center justify-between">
          <div className="relative flex-grow max-w-md">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by ID or Produce..."
              aria-label="Search inspections by ID or produce"
              className="w-full pl-9 pr-8 py-2 border border-slate-200 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-emerald-500 text-sm"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery('')}
                aria-label="Clear search"
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-slate-600"
              >
                <X className="w-4 h-4" />
              </button>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            <select
              value={gradeFilter}
              onChange={(e) => setGradeFilter(e.target.value)}
              aria-label="Filter by grade"
              className="px-3 py-2 border border-slate-200 rounded-lg bg-white text-slate-700 text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500"
            >
              <option value="all">All Grades</option>
              <option value="A">Grade A</option>
              <option value="B">Grade B</option>
              <option value="C">Grade C</option>
              <option value="D">Grade D</option>
              <option value="Reject">Reject</option>
            </select>
            <select
              value={dateFilter}
              onChange={(e) => setDateFilter(e.target.value as DateFilterRange)}
              aria-label="Filter by date range"
              className="px-3 py-2 border border-slate-200 rounded-lg bg-white text-slate-700 text-sm focus:outline-none focus:ring-2 focus:ring-emerald-500"
            >
              <option value="all">All Dates</option>
              <option value="today">Today</option>
              <option value="7d">Last 7 Days</option>
              <option value="30d">Last 30 Days</option>
            </select>
            {hasActiveFilters && (
              <button
                type="button"
                onClick={handleResetFilters}
                title="Reset filters"
                className="px-3 py-2 border border-slate-200 rounded-lg bg-white text-slate-700 hover:bg-slate-50 text-sm flex items-center gap-1.5 transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
            )}
          </div>
        </div>

        {/* Empty State vs Filtered Table */}
        {inspections.length === 0 ? (
          <div className="py-16 px-6 text-center">
            <div className="w-16 h-16 bg-emerald-50 text-emerald-600 rounded-full flex items-center justify-center mx-auto mb-4">
              <ClipboardList className="w-8 h-8" />
            </div>
            <h2 className="text-lg font-bold text-slate-900 mb-2">No inspections saved yet</h2>
            <p className="text-slate-500 text-sm max-w-md mx-auto mb-6">
              Completed produce grading results are automatically saved to your browser so you can
              review, filter, and export them anytime.
            </p>
            <Link
              to="/grade"
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white rounded-lg font-medium text-sm transition-colors shadow-sm"
            >
              <Camera className="w-4 h-4" /> Grade Your First Produce
            </Link>
          </div>
        ) : filteredInspections.length === 0 ? (
          <div className="py-16 px-6 text-center">
            <div className="w-14 h-14 bg-slate-100 text-slate-500 rounded-full flex items-center justify-center mx-auto mb-4">
              <Search className="w-6 h-6" />
            </div>
            <h2 className="text-lg font-bold text-slate-900 mb-2">No matching inspections found</h2>
            <p className="text-slate-500 text-sm mb-6">
              Try adjusting your search query, grade filter, or date range.
            </p>
            <button
              type="button"
              onClick={handleResetFilters}
              className="inline-flex items-center gap-2 px-4 py-2 border border-slate-200 bg-white hover:bg-slate-50 text-slate-700 rounded-lg font-medium text-sm transition-colors"
            >
              <RotateCcw className="w-4 h-4" /> Clear Filters
            </button>
          </div>
        ) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left text-slate-600">
                <thead className="text-xs text-slate-500 uppercase bg-slate-50/80 border-b border-slate-100">
                  <tr>
                    <th className="px-6 py-4">Inspection ID</th>
                    <th className="px-6 py-4">Produce Type</th>
                    <th className="px-6 py-4">Date</th>
                    <th className="px-6 py-4 text-center">Score</th>
                    <th className="px-6 py-4">Grade</th>
                    <th className="px-6 py-4 text-center">Defects</th>
                    <th className="px-6 py-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {paginatedInspections.map((row) => {
                    const defectCount = Array.isArray(row.defects) ? row.defects.length : 0;
                    const timeText = formatTimeOnly(row.timestamp);

                    return (
                      <tr
                        key={row.id}
                        className="border-b border-slate-50 hover:bg-slate-50 transition-colors"
                      >
                        <td className="px-6 py-4 font-mono text-xs font-semibold text-slate-900">
                          {row.id}
                        </td>
                        <td className="px-6 py-4 font-medium text-slate-800">{row.produce}</td>
                        <td className="px-6 py-4 text-slate-500">
                          <div>{row.date}</div>
                          {timeText && <div className="text-xs text-slate-400">{timeText}</div>}
                        </td>
                        <td className="px-6 py-4 text-center font-semibold text-slate-900">
                          {row.quality_score}
                        </td>
                        <td className="px-6 py-4">
                          <span
                            className={`px-2.5 py-1 rounded-md text-xs font-bold inline-block w-16 text-center ${getGradeBadgeClasses(
                              row.grade,
                            )}`}
                          >
                            {row.grade}
                          </span>
                        </td>
                        <td className="px-6 py-4 text-center">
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
                        <td className="px-6 py-4">
                          <div className="flex items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setSelectedRecord(row)}
                              className="p-1.5 text-slate-400 hover:text-emerald-600 hover:bg-emerald-50 rounded transition-colors"
                              title="View Details"
                              aria-label={`View details for ${row.id}`}
                            >
                              <Eye className="w-4 h-4" />
                            </button>
                            <button
                              type="button"
                              onClick={() => handleExportSingleCsv(row)}
                              className="p-1.5 text-slate-400 hover:text-emerald-600 hover:bg-emerald-50 rounded transition-colors"
                              title="Export Record as CSV"
                              aria-label={`Export ${row.id} as CSV`}
                            >
                              <Download className="w-4 h-4" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setPendingDelete({ mode: 'single', record: row })}
                              className="p-1.5 text-slate-400 hover:text-red-600 hover:bg-red-50 rounded transition-colors"
                              title="Delete Record"
                              aria-label={`Delete ${row.id}`}
                            >
                              <Trash2 className="w-4 h-4" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Pagination Footer */}
            <div className="p-4 border-t border-slate-100 flex flex-col sm:flex-row items-center justify-between gap-3 text-sm text-slate-500">
              <div>
                Showing {showingStart} to {showingEnd} of {filteredInspections.length}{' '}
                {filteredInspections.length === 1 ? 'entry' : 'entries'}
                {hasActiveFilters && ` (filtered from ${inspections.length} total)`}
              </div>
              {totalPages > 1 && (
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    disabled={safePage <= 1}
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                    className="px-3 py-1 border border-slate-200 rounded bg-white text-slate-700 hover:bg-slate-50 disabled:bg-slate-50 disabled:text-slate-400 disabled:cursor-not-allowed"
                  >
                    Previous
                  </button>
                  {Array.from({ length: totalPages }, (_, index) => index + 1).map((pageNum) => (
                    <button
                      type="button"
                      key={pageNum}
                      onClick={() => setCurrentPage(pageNum)}
                      className={`px-3 py-1 border border-slate-200 rounded ${
                        pageNum === safePage
                          ? 'bg-emerald-600 text-white border-emerald-600 font-medium'
                          : 'bg-white hover:bg-slate-50 text-slate-700'
                      }`}
                    >
                      {pageNum}
                    </button>
                  ))}
                  <button
                    type="button"
                    disabled={safePage >= totalPages}
                    onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                    className="px-3 py-1 border border-slate-200 rounded bg-white text-slate-700 hover:bg-slate-50 disabled:bg-slate-50 disabled:text-slate-400 disabled:cursor-not-allowed"
                  >
                    Next
                  </button>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Inspection Details Modal */}
      {selectedRecord && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="inspection-detail-title"
          className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-[1px] flex items-center justify-center p-4"
          onClick={() => setSelectedRecord(null)}
        >
          <div
            className="bg-white rounded-2xl shadow-xl border border-slate-200 max-w-2xl w-full max-h-[90vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="px-6 py-4 border-b border-slate-100 flex items-start justify-between gap-4 sticky top-0 bg-white z-10">
              <div>
                <div className="flex items-center gap-2 flex-wrap">
                  <h2 id="inspection-detail-title" className="text-xl font-bold text-slate-900">
                    {selectedRecord.produce} Inspection
                  </h2>
                  <span className="font-mono text-xs bg-slate-100 text-slate-700 px-2 py-0.5 rounded font-semibold">
                    {selectedRecord.id}
                  </span>
                </div>
                <p className="text-xs text-slate-500 mt-1 flex items-center gap-1.5">
                  <Calendar className="w-3.5 h-3.5" />
                  {formatDateTime(selectedRecord.timestamp, selectedRecord.date)}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedRecord(null)}
                aria-label="Close inspection details"
                className="p-1.5 text-slate-400 hover:text-slate-600 hover:bg-slate-100 rounded-lg transition-colors"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-6 space-y-6">
              {/* Top Score & Summary Row */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="bg-slate-50 rounded-xl p-4 border border-slate-100 text-center">
                  <div className="text-xs uppercase font-semibold text-slate-500 mb-1">Grade</div>
                  <div className={`text-4xl font-black ${getGradeTextColor(selectedRecord.grade)}`}>
                    {selectedRecord.grade}
                  </div>
                </div>
                <div className="bg-slate-50 rounded-xl p-4 border border-slate-100 text-center">
                  <div className="text-xs uppercase font-semibold text-slate-500 mb-1">
                    Quality Score
                  </div>
                  <div className="text-3xl font-bold text-slate-900">
                    {selectedRecord.quality_score}{' '}
                    <span className="text-sm font-normal text-slate-400">/ 100</span>
                  </div>
                  <div className="w-full bg-slate-200 rounded-full h-1.5 mt-2">
                    <div
                      className={`h-1.5 rounded-full ${
                        selectedRecord.quality_score >= 90
                          ? 'bg-emerald-500'
                          : selectedRecord.quality_score >= 75
                            ? 'bg-blue-500'
                            : selectedRecord.quality_score >= 55
                              ? 'bg-amber-500'
                              : 'bg-red-500'
                      }`}
                      style={{ width: `${selectedRecord.quality_score}%` }}
                    />
                  </div>
                </div>
                <div className="bg-slate-50 rounded-xl p-4 border border-slate-100 text-center">
                  <div className="text-xs uppercase font-semibold text-slate-500 mb-1">
                    Freshness Stage
                  </div>
                  <div className="text-lg font-bold text-slate-900 mt-1">
                    {selectedRecord.freshness_stage || 'Not available'}
                  </div>
                  {typeof selectedRecord.freshness_confidence === 'number' && (
                    <div className="text-xs text-slate-500 mt-0.5">
                      Confidence: {(selectedRecord.freshness_confidence * 100).toFixed(0)}%
                    </div>
                  )}
                </div>
              </div>

              {/* Metrics & Provider Metadata */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
                <div className="p-4 rounded-xl border border-slate-100 bg-white">
                  <div className="text-xs font-semibold uppercase text-slate-500 mb-1">
                    Affected Surface Area
                  </div>
                  <div className="font-bold text-slate-900">
                    {typeof selectedRecord.total_defect_area_percent === 'number'
                      ? `${selectedRecord.total_defect_area_percent.toFixed(1)}%`
                      : 'Not available'}
                  </div>
                </div>
                <div className="p-4 rounded-xl border border-slate-100 bg-white">
                  <div className="text-xs font-semibold uppercase text-slate-500 mb-1 flex items-center gap-1.5">
                    <Cpu className="w-3.5 h-3.5 text-emerald-600" /> Analysis Provider
                  </div>
                  <div className="font-semibold text-slate-900">
                    {formatProviderDisplay(
                      selectedRecord.provider,
                      selectedRecord.model,
                      selectedRecord.model_version,
                    )}
                  </div>
                  {typeof selectedRecord.model_confidence === 'number' && (
                    <div className="text-xs text-slate-500 mt-0.5">
                      Model confidence: {(selectedRecord.model_confidence * 100).toFixed(1)}%
                    </div>
                  )}
                </div>
              </div>

              {/* Detected Defects */}
              <div>
                <h3 className="text-sm font-bold text-slate-900 mb-3 flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 text-amber-500" />
                  Detected Defects ({selectedRecord.defects.length})
                </h3>
                {selectedRecord.defects.length > 0 ? (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {selectedRecord.defects.map((defect, index) => {
                      const areaPart =
                        typeof defect.affected_area_percent === 'number'
                          ? `Area: ${defect.affected_area_percent.toFixed(1)}%`
                          : null;
                      const confPart =
                        typeof defect.confidence === 'number'
                          ? `Conf: ${(defect.confidence * 100).toFixed(0)}%`
                          : null;
                      const detailLine = [areaPart, confPart].filter(Boolean).join(' | ');

                      return (
                        <div
                          key={`${defect.type}-${index}`}
                          className={`p-3 rounded-lg border flex items-start justify-between gap-2 ${
                            defect.severity === 'high'
                              ? 'bg-red-50 border-red-100'
                              : defect.severity === 'medium'
                                ? 'bg-amber-50 border-amber-100'
                                : 'bg-yellow-50 border-yellow-100'
                          }`}
                        >
                          <div>
                            <div className="font-semibold text-slate-900 capitalize text-sm">
                              {defect.type.replace(/_/g, ' ')}
                            </div>
                            {detailLine && (
                              <div className="text-xs text-slate-600 mt-0.5">{detailLine}</div>
                            )}
                          </div>
                          <span
                            className={`px-2 py-0.5 text-[10px] uppercase font-bold rounded-full ${
                              defect.severity === 'high'
                                ? 'bg-red-200 text-red-800'
                                : defect.severity === 'medium'
                                  ? 'bg-amber-200 text-amber-800'
                                  : 'bg-yellow-200 text-yellow-800'
                            }`}
                          >
                            {defect.severity}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="p-3.5 bg-emerald-50 text-emerald-700 rounded-lg text-sm flex items-center gap-2">
                    <CheckCircle className="w-4 h-4 flex-shrink-0" />
                    No defects detected on visible surfaces.
                  </div>
                )}
              </div>

              {/* Recommendation & Explanation */}
              <div className="bg-emerald-900 rounded-xl p-5 text-white">
                <h3 className="text-xs uppercase tracking-wide font-bold text-emerald-200 mb-1.5">
                  Recommendation
                </h3>
                <p className="text-base font-medium leading-relaxed">
                  {selectedRecord.recommendation || 'No recommendation provided.'}
                </p>
                {selectedRecord.explanation && (
                  <div className="mt-4 pt-4 border-t border-emerald-800">
                    <h4 className="text-xs uppercase tracking-wide font-bold text-emerald-200 mb-1">
                      Explanation
                    </h4>
                    <p className="text-sm text-emerald-50 leading-relaxed">
                      {selectedRecord.explanation}
                    </p>
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="px-6 py-4 border-t border-slate-100 bg-slate-50/70 flex flex-wrap justify-between items-center gap-3">
              <button
                type="button"
                onClick={() => setPendingDelete({ mode: 'single', record: selectedRecord })}
                className="px-3.5 py-2 text-sm text-red-700 hover:bg-red-50 border border-red-200 bg-white rounded-lg font-medium flex items-center gap-1.5 transition-colors"
              >
                <Trash2 className="w-4 h-4" /> Delete
              </button>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => handleExportSingleCsv(selectedRecord)}
                  className="px-4 py-2 text-sm bg-white border border-slate-200 text-slate-700 hover:bg-slate-50 rounded-lg font-medium flex items-center gap-1.5 transition-colors"
                >
                  <Download className="w-4 h-4" /> Export CSV
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedRecord(null)}
                  className="px-4 py-2 text-sm bg-emerald-600 text-white hover:bg-emerald-700 rounded-lg font-medium transition-colors"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Delete Confirmation Modal */}
      {pendingDelete && (
        <div
          role="alertdialog"
          aria-modal="true"
          aria-labelledby="delete-confirm-title"
          className="fixed inset-0 z-[60] bg-slate-900/50 backdrop-blur-[1px] flex items-center justify-center p-4"
          onClick={() => setPendingDelete(null)}
        >
          <div
            className="bg-white rounded-2xl shadow-xl border border-slate-200 max-w-md w-full p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start gap-3 mb-4">
              <div className="w-10 h-10 rounded-full bg-red-100 text-red-600 flex items-center justify-center flex-shrink-0">
                <AlertTriangle className="w-5 h-5" />
              </div>
              <div>
                <h3 id="delete-confirm-title" className="text-lg font-bold text-slate-900">
                  {pendingDelete.mode === 'single'
                    ? 'Delete Inspection Record?'
                    : 'Clear All Inspection History?'}
                </h3>
                <p className="text-sm text-slate-600 mt-1">
                  {pendingDelete.mode === 'single'
                    ? `This will permanently remove inspection ${pendingDelete.record.id} (${pendingDelete.record.produce}) from local browser storage.`
                    : `This will permanently remove all ${inspections.length} saved inspection records from local browser storage.`}
                </p>
              </div>
            </div>
            <div className="flex justify-end gap-3 mt-6">
              <button
                type="button"
                onClick={() => setPendingDelete(null)}
                className="px-4 py-2 text-sm border border-slate-200 bg-white text-slate-700 rounded-lg hover:bg-slate-50 font-medium transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                className="px-4 py-2 text-sm bg-red-600 text-white rounded-lg hover:bg-red-700 font-medium transition-colors"
              >
                {pendingDelete.mode === 'single' ? 'Delete Record' : 'Clear All'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
