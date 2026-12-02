import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

class InMemoryStorage implements Storage {
  private readonly store = new Map<string, string>();
  get length(): number {
    return this.store.size;
  }
  clear(): void {
    this.store.clear();
  }
  getItem(key: string): string | null {
    return this.store.has(key) ? this.store.get(key)! : null;
  }
  key(index: number): string | null {
    return Array.from(this.store.keys())[index] ?? null;
  }
  removeItem(key: string): void {
    this.store.delete(key);
  }
  setItem(key: string, value: string): void {
    this.store.set(key, String(value));
  }
}

const mockStorage = new InMemoryStorage();
const eventBus = new EventTarget();

Object.defineProperty(globalThis, 'localStorage', {
  value: mockStorage,
  configurable: true,
  writable: true,
});

Object.defineProperty(globalThis, 'window', {
  value: {
    addEventListener: eventBus.addEventListener.bind(eventBus),
    removeEventListener: eventBus.removeEventListener.bind(eventBus),
    dispatchEvent: eventBus.dispatchEvent.bind(eventBus),
  },
  configurable: true,
  writable: true,
});

import {
  INSPECTIONS_STORAGE_KEY,
  calculateInspectionStats,
  clearInspections,
  createInspectionFromAnalysis,
  deleteInspection,
  exportInspectionsToCsv,
  filterInspections,
  getAllInspections,
  getInspectionById,
  saveInspection,
  subscribeToInspections,
} from '../src/lib/inspectionStorage';
import Navigation from '../src/components/Navigation';
import Home from '../src/pages/Home';
import Grade from '../src/pages/Grade';
import History from '../src/pages/History';
import Dashboard from '../src/pages/Dashboard';
import HowItWorks from '../src/pages/HowItWorks';
import About from '../src/pages/About';

function renderRoute(initialEntry: string): string {
  return renderToStaticMarkup(
    createElement(
      MemoryRouter,
      { initialEntries: [initialEntry] },
      createElement(Navigation),
      createElement(
        Routes,
        null,
        createElement(Route, { path: '/', element: createElement(Home) }),
        createElement(Route, { path: '/grade', element: createElement(Grade) }),
        createElement(Route, { path: '/history', element: createElement(History) }),
        createElement(Route, { path: '/dashboard', element: createElement(Dashboard) }),
        createElement(Route, { path: '/how-it-works', element: createElement(HowItWorks) }),
        createElement(Route, { path: '/about', element: createElement(About) }),
      ),
    ),
  );
}

let eventsReceived = 0;
const unsubscribe = subscribeToInspections(() => {
  eventsReceived += 1;
});

// 1. Empty state across storage, stats, History, and Dashboard
assert.deepEqual(getAllInspections(), []);
const emptyStats = calculateInspectionStats();
assert.equal(emptyStats.totalInspected, 0);
assert.equal(emptyStats.averageScore, 0);
assert.equal(emptyStats.rejectionRate, 0);
assert.equal(emptyStats.sevenDayTrend.length, 7);
assert.ok(emptyStats.sevenDayTrend.every((d) => d.count === 0 && d.averageScore === null));

const emptyHistoryHtml = renderRoute('/history');
assert.ok(emptyHistoryHtml.includes('No inspections saved yet'));
const emptyDashboardHtml = renderRoute('/dashboard');
assert.ok(emptyDashboardHtml.includes('No grade data yet'));
assert.ok(emptyDashboardHtml.includes('No inspections recorded in the last 7 days'));
console.log('[PASS] Empty storage, stats, History, and Dashboard rendering');

// 2. Reject invalid / failed / ai_available=false payloads
assert.equal(createInspectionFromAnalysis({ success: false, quality_score: 95, grade: 'A' }, 'Apple'), null);
assert.equal(createInspectionFromAnalysis({ ai_available: false, produce: 'Apple' }, 'Apple'), null);
assert.equal(createInspectionFromAnalysis({ success: true, ai_available: true, produce: 'Apple' }, 'Apple'), null);
assert.equal(getAllInspections().length, 0);
console.log('[PASS] Failed and incomplete analysis responses are never saved');

// 3. Save records across grades and dates + duplicate prevention
const now = new Date();
const daysAgo = (n: number) => new Date(now.getTime() - n * 24 * 60 * 60 * 1000);

const r1 = createInspectionFromAnalysis(
  {
    success: true,
    ai_available: true,
    provider: 'gemini',
    model: 'gemini-2.5-flash',
    produce: 'apple',
    quality_score: 94,
    grade: 'A',
    ripeness: { stage: 'Ripe', confidence: 0.93 },
    defects: [{ type: 'dark_spot', severity: 'low', confidence: 0.85, affected_area_percent: 1.0 }],
    total_defect_area_percent: 1.0,
    recommendation: 'Premium retail, ready for shelf.',
  },
  'Apple',
  'INS-FINAL-001',
  now,
);
assert.ok(r1);
assert.equal(saveInspection(r1).saved, true);
assert.equal(saveInspection(r1).duplicate, true);
assert.equal(getAllInspections().length, 1);

const r2 = createInspectionFromAnalysis(
  {
    success: true,
    ai_available: true,
    provider: 'ml',
    produce: 'apple',
    quality_score: 24,
    grade: 'Reject',
    ripeness: { stage: 'Decayed', confidence: 0.95 },
    defects: [
      { type: 'rot', severity: 'high', confidence: 0.94, affected_area_percent: 32.0 },
      { type: 'bruise', severity: 'medium', confidence: 0.81, affected_area_percent: 5.0 },
    ],
    total_defect_area_percent: 37.0,
    recommendation: 'Reject for normal retail; discard "spoiled" lot.',
  },
  'Apple',
  'INS-FINAL-002',
  daysAgo(3),
);
assert.ok(r2);
assert.equal(saveInspection(r2).saved, true);
assert.equal(eventsReceived, 2);
console.log('[PASS] Persistence, duplicate guard, and live event dispatch');

// 4. Filters, Dashboard stats, and CSV export
const all = getAllInspections();
assert.equal(filterInspections(all, { search: 'final-002' }, now).length, 1);
assert.equal(filterInspections(all, { grade: 'Reject' }, now).length, 1);
assert.equal(filterInspections(all, { dateRange: 'today' }, now).length, 1);
assert.equal(filterInspections(all, { dateRange: '7d' }, now).length, 2);

const stats = calculateInspectionStats(all, now);
assert.equal(stats.totalInspected, 2);
assert.equal(stats.inspectionsToday, 1);
assert.equal(stats.gradeACount, 1);
assert.equal(stats.rejectionCount, 1);
assert.equal(stats.rejectionRate, 50);
assert.equal(stats.averageScore, 59);
assert.equal(stats.totalDefects, 3);
assert.equal(stats.sevenDayTrend[6].count, 1);
assert.equal(stats.sevenDayTrend[6].averageScore, 94);
assert.equal(stats.sevenDayTrend[5].count, 0);
assert.equal(stats.sevenDayTrend[5].averageScore, null);

const csv = exportInspectionsToCsv(all);
assert.equal(csv.split('\r\n').length, 3);
assert.ok(csv.includes('"Premium retail, ready for shelf."'));
assert.ok(csv.includes('"Reject for normal retail; discard ""spoiled"" lot."'));
console.log('[PASS] Filtering, dashboard statistics, 7-day trend, and RFC 4180 CSV export');

// 5. Render all routes cleanly with populated data and verify no dead buttons
const homeHtml = renderRoute('/');
assert.ok(homeHtml.includes('Grade Produce'));
assert.ok(homeHtml.includes('View Dashboard'));
assert.ok(!homeHtml.includes('Sign In'));
assert.ok(homeHtml.includes('Open navigation menu'));

const gradeHtml = renderRoute('/grade');
assert.ok(gradeHtml.includes('What type of produce are you grading?'));

const historyHtml = renderRoute('/history');
assert.ok(historyHtml.includes('INS-FINAL-001'));
assert.ok(historyHtml.includes('INS-FINAL-002'));

const dashboardHtml = renderRoute('/dashboard');
assert.ok(dashboardHtml.includes('INS-FINAL-001'));
assert.ok(dashboardHtml.includes('50.0%'));

const howHtml = renderRoute('/how-it-works');
assert.ok(howHtml.includes('EfficientNet-B0'));
assert.ok(howHtml.includes('YOLO11'));

const aboutHtml = renderRoute('/about');
assert.ok(aboutHtml.includes('About AgriGrade AI'));
console.log('[PASS] All 6 frontend routes and responsive Navigation render cleanly');

// 6. Delete, corrupted storage recovery, and clear
assert.equal(deleteInspection('INS-FINAL-002'), true);
assert.equal(getInspectionById('INS-FINAL-002'), null);
assert.equal(getAllInspections().length, 1);

mockStorage.setItem(INSPECTIONS_STORAGE_KEY, '{not valid json');
assert.deepEqual(getAllInspections(), []);

assert.equal(clearInspections(), true);
unsubscribe();
console.log('[PASS] Deletion, corrupted storage recovery, and clear history');
console.log('\nALL FRONTEND STORAGE, ANALYTICS, AND ROUTE RENDER TESTS PASSED!');
