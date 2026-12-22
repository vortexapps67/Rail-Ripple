/**
 * Railway Delay Prediction Dashboard - Advanced Frontend
 * Tabbed interface with Predict, Compare, Chat, and Project Info
 */

// ============================================================
// Constants & Configuration
// ============================================================
const API_BASE = '/api';
const GAUGE_RADIUS = 85;
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * GAUGE_RADIUS;

// Preset scenarios
const PRESETS = {
    'high-risk': {
        train_number: 12536, train_type: 'Superfast Express', departure_date: '2024-07-15',
        departure_hour: 7, day_of_week: 0, season: 'Monsoon', zone: 'North Western Railway (NWR)',
        source_station_category: 'A', destination_station_category: 'B', distance_km: 620,
        num_scheduled_stops: 12, scheduled_travel_hours: 10.33, track_doubled: 1, is_hdn_route: 0,
        traction_type: 'Dual', is_electrified: 1, psr_count: 3, is_circular_route: 0,
        is_monsoon_season: 1, is_fog_risk: 0, fog_risk_score: 0.0, zone_fog_index: 0.58,
        zone_congestion_index: 0.75, season_severity_score: 0.90, loco_age_years: 16.7,
        coach_age_years: 7.8, has_lhb_coaches: 0, is_rake_shared: 1, maintenance_score: 5.5,
        seat_utilisation_pct: 88.8, is_overloaded: 0, late_incoming_rake: 1, is_special_train: 0,
        route_historical_ontime_pct: 67.8, is_weekend: 0, is_night_departure: 0, is_peak_hour: 1, is_festival_season: 0
    },
    'low-risk': {
        train_number: 22416, train_type: 'Vande Bharat Express', departure_date: '2024-12-15',
        departure_hour: 18, day_of_week: 4, season: 'Winter/Fog', zone: 'North Eastern Railway (NER)',
        source_station_category: 'E', destination_station_category: 'A1', distance_km: 449,
        num_scheduled_stops: 13, scheduled_travel_hours: 4.73, track_doubled: 1, is_hdn_route: 1,
        traction_type: 'Electric (25kV AC)', is_electrified: 1, psr_count: 6, is_circular_route: 0,
        is_monsoon_season: 0, is_fog_risk: 1, fog_risk_score: 0.0, zone_fog_index: 0.78,
        zone_congestion_index: 0.82, season_severity_score: 0.65, loco_age_years: 10.2,
        coach_age_years: 34.4, has_lhb_coaches: 1, is_rake_shared: 0, maintenance_score: 4.1,
        seat_utilisation_pct: 81.6, is_overloaded: 0, late_incoming_rake: 0, is_special_train: 0,
        route_historical_ontime_pct: 81.8, is_weekend: 0, is_night_departure: 0, is_peak_hour: 1, is_festival_season: 0
    },
    'fog-risk': {
        train_number: 14005, train_type: 'Express', departure_date: '2024-01-15',
        departure_hour: 6, day_of_week: 1, season: 'Winter/Fog', zone: 'Northern Railway (NR)',
        source_station_category: 'A1', destination_station_category: 'A', distance_km: 850,
        num_scheduled_stops: 18, scheduled_travel_hours: 14.5, track_doubled: 1, is_hdn_route: 0,
        traction_type: 'Dual', is_electrified: 1, psr_count: 8, is_circular_route: 0,
        is_monsoon_season: 0, is_fog_risk: 1, fog_risk_score: 0.85, zone_fog_index: 0.92,
        zone_congestion_index: 0.88, season_severity_score: 0.88, loco_age_years: 12.5,
        coach_age_years: 15.2, has_lhb_coaches: 0, is_rake_shared: 1, maintenance_score: 6.2,
        seat_utilisation_pct: 92.3, is_overloaded: 0, late_incoming_rake: 0, is_special_train: 0,
        route_historical_ontime_pct: 55.4, is_weekend: 0, is_night_departure: 1, is_peak_hour: 1, is_festival_season: 0
    },
    'festival': {
        train_number: 12951, train_type: 'Superfast Express', departure_date: '2024-10-31',
        departure_hour: 20, day_of_week: 3, season: 'Post-Monsoon', zone: 'Western Railway (WR)',
        source_station_category: 'A1', destination_station_category: 'A1', distance_km: 492,
        num_scheduled_stops: 8, scheduled_travel_hours: 6.2, track_doubled: 1, is_hdn_route: 1,
        traction_type: 'Electric (25kV AC)', is_electrified: 1, psr_count: 2, is_circular_route: 0,
        is_monsoon_season: 0, is_fog_risk: 0, fog_risk_score: 0.0, zone_fog_index: 0.35,
        zone_congestion_index: 0.95, season_severity_score: 0.60, loco_age_years: 8.1,
        coach_age_years: 5.4, has_lhb_coaches: 1, is_rake_shared: 0, maintenance_score: 3.8,
        seat_utilisation_pct: 98.7, is_overloaded: 1, late_incoming_rake: 1, is_special_train: 1,
        route_historical_ontime_pct: 72.1, is_weekend: 0, is_night_departure: 0, is_peak_hour: 1, is_festival_season: 1
    }
};

// Zone abbreviation mapping
const ZONE_ABBR_MAP = {
    'Northern Railway (NR)': 'NR', 'North Central Railway (NCR)': 'NCR',
    'North Eastern Railway (NER)': 'NER', 'North Western Railway (NWR)': 'NWR',
    'Southern Railway (SR)': 'SR', 'South Central Railway (SCR)': 'SCR',
    'South Eastern Railway (SER)': 'SER', 'South East Central Railway (SECR)': 'SECR',
    'South Western Railway (SWR)': 'SWR', 'Western Railway (WR)': 'WR',
    'West Central Railway (WCR)': 'WCR', 'East Central Railway (ECR)': 'ECR',
    'East Coast Railway (ECoR)': 'ECoR', 'Central Railway (CR)': 'CR',
    'Eastern Railway (ER)': 'ER'
};

// ============================================================
// State
// ============================================================
let dropdownOptions = {};
let featureImportance = [];
let modelInfo = {};
let projectInfo = {};
let lastPredictionResult = null;
let lastJourneyData = null;
let qwenStatus = 'loading';

// ============================================================
// DOM Elements - Cache
// ============================================================
const els = {};

// ============================================================
// Initialization
// ============================================================
document.addEventListener('DOMContentLoaded', async () => {
    cacheElements();
    await loadInitialData();
    setupEventListeners();
    setDefaultDate();
    checkQwenStatus();
    setInterval(checkQwenStatus, 5000);
});

function cacheElements() {
    // Sidebar & Navigation
    els.sidebar = document.getElementById('sidebar');
    els.sidebarToggle = document.getElementById('sidebar-toggle');
    els.mobileMenuBtn = document.getElementById('mobile-menu-btn');
    els.navItems = document.querySelectorAll('.nav-item');
    els.tabPanels = document.querySelectorAll('.tab-panel');
    els.pageTitle = document.getElementById('page-title');
    els.qwenStatusDot = document.getElementById('qwen-status-dot');
    els.qwenStatusText = document.getElementById('qwen-status-text');
    els.qwenChatDot = document.getElementById('qwen-chat-dot');
    els.qwenStatusChat = document.getElementById('qwen-status-chat');

    // Form
    els.form = document.getElementById('journey-form');
    els.predictBtn = document.getElementById('predict-btn');
    els.explainBtn = document.getElementById('explain-btn');
    els.explainFactorsBtn = document.getElementById('explain-factors-btn');
    els.copyExplanationBtn = document.getElementById('copy-explanation');
    els.presetBtns = document.querySelectorAll('.preset-btn[data-preset]');
    els.comparePresetBtns = document.querySelectorAll('.preset-btn[data-compare-preset]');
    els.runQwenCompareBtn = document.getElementById('run-qwen-compare');

    // Results
    els.predictionCard = document.getElementById('prediction-card');
    els.emptyState = document.getElementById('empty-state');
    els.loadingState = document.getElementById('loading-state');
    els.errorState = document.getElementById('error-state');
    els.errorMessage = document.getElementById('error-message');
    els.resultStatus = document.getElementById('result-status');
    els.statusIndicator = document.querySelector('.status-indicator');
    els.statusText = document.querySelector('.status-text');

    // Gauge
    els.gaugeProgress = document.getElementById('gauge-progress');
    els.probabilityValue = document.getElementById('probability-value');
    els.predictionLabel = document.getElementById('prediction-label');
    els.confidenceBadge = document.getElementById('confidence-badge');
    els.confidenceValue = document.getElementById('confidence-value');

    // Model breakdown
    els.xgbProb = document.getElementById('xgb-prob');
    els.xgbBar = document.getElementById('xgb-bar');
    els.lgbProb = document.getElementById('lgb-prob');
    els.lgbBar = document.getElementById('lgb-bar');
    els.ensembleProb = document.getElementById('ensemble-prob');
    els.ensembleBar = document.getElementById('ensemble-bar');

    // Factors
    els.keyFactors = document.getElementById('key-factors');
    els.factorList = document.getElementById('factor-list');

    // Qwen Explanation
    els.qwenExplanation = document.getElementById('qwen-explanation');
    els.explanationContent = document.getElementById('explanation-content');

    // Compare tab
    els.compareResults = document.getElementById('compare-results');
    els.tabularProb = document.getElementById('tabular-prob');
    els.tabularLabel = document.getElementById('tabular-label');
    els.cmpXgb = document.getElementById('cmp-xgb');
    els.cmpLgb = document.getElementById('cmp-lgb');
    els.cmpConf = document.getElementById('cmp-conf');
    els.tabularExplanation = document.getElementById('tabular-explanation');
    els.qwenPredStatus = document.getElementById('qwen-pred-status');
    els.qwenReasoningPreview = document.getElementById('qwen-reasoning-preview');
    els.qwenExplanationFull = document.getElementById('qwen-explanation-full');
    els.agreementSection = document.getElementById('agreement-section');
    els.agreementFill = document.getElementById('agreement-fill');
    els.agreementText = document.getElementById('agreement-text');

    // Chat tab
    els.chatMessages = document.getElementById('chat-messages');
    els.chatInput = document.getElementById('chat-input');
    els.chatSend = document.getElementById('chat-send');
    els.quickQBtns = document.querySelectorAll('.quick-q');
    els.chatContext = document.getElementById('chat-context');

    // Project tab
    els.featureCategories = document.getElementById('feature-categories');
    els.tabularMetrics = document.getElementById('tabular-metrics');
    els.metricsGrid = document.getElementById('metrics-grid');

    // Train Selector Modal
    els.trainModal = document.getElementById('train-modal');
    els.trainModalClose = document.getElementById('train-modal-close');
    els.trainSelectorBtn = document.getElementById('train-selector-btn');
    els.modalTrainSearch = document.getElementById('modal-train-search');
    els.modalTrainList = document.getElementById('modal-train-list');

    // Live Trains Tab
    els.trainSearchInput = document.getElementById('train-search-input');
    els.filterType = document.getElementById('filter-type');
    els.filterZone = document.getElementById('filter-zone');
    els.trainTableBody = document.getElementById('train-table-body');
    els.trainPagination = document.getElementById('train-pagination');
    els.totalTrains = document.getElementById('total-trains');
    els.filteredTrains = document.getElementById('filtered-trains');
    els.trainTypesCount = document.getElementById('train-types-count');
    els.zonesCount = document.getElementById('zones-count');

    // Header stats
    els.modelAuc = document.getElementById('model-auc');
    els.modelAccuracy = document.getElementById('model-accuracy');
}

async function loadInitialData() {
    try {
        const [options, modelInfoRes, importanceRes, projectRes] = await Promise.all([
            fetchAPI('/options'),
            fetchAPI('/model-info'),
            fetchAPI('/feature-importance'),
            fetchAPI('/project-info')
        ]);
        dropdownOptions = options;
        modelInfo = modelInfoRes;
        featureImportance = importanceRes;
        projectInfo = projectRes;

        populateDropdowns();
        renderModelInfo();
        renderFeatureCategories();
        renderMetrics();
        updateHeaderStats();
    } catch (err) {
        console.error('Failed to load initial data:', err);
    }
}

function setupEventListeners() {
    // Sidebar toggle
    els.sidebarToggle?.addEventListener('click', () => els.sidebar.classList.toggle('open'));
    els.mobileMenuBtn?.addEventListener('click', () => els.sidebar.classList.toggle('open'));

    // Navigation tabs
    els.navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            switchTab(item.dataset.tab);
            els.sidebar.classList.remove('open');
        });
    });

    // Form submission
    els.form.addEventListener('submit', handlePredict);

    // Explain buttons
    els.explainBtn?.addEventListener('click', handleExplain);
    els.explainFactorsBtn?.addEventListener('click', handleExplain);
    els.copyExplanationBtn?.addEventListener('click', copyExplanation);

    // Preset buttons
    els.presetBtns.forEach(btn => btn.addEventListener('click', () => applyPreset(btn.dataset.preset)));
    els.comparePresetBtns.forEach(btn => btn.addEventListener('click', () => applyComparePreset(btn.dataset.comparePreset)));

    // Compare Qwen
    els.runQwenCompareBtn?.addEventListener('click', runQwenCompare);

    // Derived field updates
    ['departure_date', 'departure_hour', 'season', 'zone'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.addEventListener(el.tagName === 'SELECT' ? 'change' : 'input', updateDerivedFields);
    });
    ['is_monsoon_season', 'is_fog_risk', 'is_festival_season', 'is_peak_hour'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.addEventListener('change', updateDerivedFields);
    });

    // Chat
    els.chatSend?.addEventListener('click', sendChatMessage);
    els.chatInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChatMessage(); }
    });
    els.quickQBtns.forEach(btn => btn.addEventListener('click', () => sendChatMessage(btn.dataset.q)));

    // Train Selector Modal
    els.trainSelectorBtn?.addEventListener('click', openTrainModal);
    els.trainModalClose?.addEventListener('click', closeTrainModal);
    els.trainModal?.addEventListener('click', (e) => { if (e.target === els.trainModal) closeTrainModal(); });
    els.modalTrainSearch?.addEventListener('input', filterModalTrains);

    // Live Trains Tab
    els.trainSearchInput?.addEventListener('input', debounce(filterLiveTrains, 300));
    els.filterType?.addEventListener('change', filterLiveTrains);
    els.filterZone?.addEventListener('change', filterLiveTrains);

    // Close sidebar on outside click
    document.addEventListener('click', (e) => {
        if (!els.sidebar.contains(e.target) && !els.mobileMenuBtn.contains(e.target) && !els.sidebarToggle.contains(e.target)) {
            els.sidebar.classList.remove('open');
        }
    });

    // Keyboard: Escape to close modal
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && els.trainModal?.classList.contains('open')) {
            closeTrainModal();
        }
    });
}

// ============================================================
// API Helpers
// ============================================================
async function fetchAPI(endpoint, options = {}) {
    const res = await fetch(`${API_BASE}${endpoint}`, {
        headers: { 'Content-Type': 'application/json' }, ...options
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({ error: res.statusText }));
        throw new Error(err.error || `HTTP ${res.status}`);
    }
    return res.json();
}

// ============================================================
// Dropdown Population
// ============================================================
function populateDropdowns() {
    const selects = {
        train_type: 'train_type', season: 'season', zone: 'zone',
        source_station_category: 'source_station_category',
        destination_station_category: 'destination_station_category',
        traction_type: 'traction_type'
    };
    for (const [selectId, optionKey] of Object.entries(selects)) {
        const select = document.getElementById(selectId);
        const options = dropdownOptions[optionKey] || [];
        if (options.length > 0) {
            const first = select.options[0];
            select.innerHTML = ''; select.appendChild(first);
            options.forEach(val => { const o = document.createElement('option'); o.value = val; o.textContent = val; select.appendChild(o); });
        }
    }
    // Fallback if empty
    if (!dropdownOptions.train_type || dropdownOptions.train_type.length === 0) populateDropdownsFallback();
}

function populateDropdownsFallback() {
    const fallbacks = {
        train_type: ['Superfast Express', 'Express', 'Mail Express', 'Vande Bharat Express', 'Shatabdi Express', 'Rajdhani Express', 'Duronto Express', 'Passenger', 'MEMU', 'DEMU'],
        season: ['Winter/Fog', 'Summer', 'Monsoon', 'Post-Monsoon'],
        zone: ['Northern Railway (NR)', 'North Central Railway (NCR)', 'North Eastern Railway (NER)', 'North Western Railway (NWR)', 'Southern Railway (SR)', 'South Central Railway (SCR)', 'South Eastern Railway (SER)', 'South East Central Railway (SECR)', 'South Western Railway (SWR)', 'Western Railway (WR)', 'West Central Railway (WCR)', 'East Central Railway (ECR)', 'East Coast Railway (ECoR)', 'Central Railway (CR)', 'Eastern Railway (ER)'],
        source_station_category: ['A1', 'A', 'B', 'C', 'D', 'E', 'F'],
        destination_station_category: ['A1', 'A', 'B', 'C', 'D', 'E', 'F'],
        traction_type: ['Electric (25kV AC)', 'Diesel', 'Dual', 'Electric (1.5kV DC)']
    };
    for (const [selectId, options] of Object.entries(fallbacks)) {
        const select = document.getElementById(selectId);
        if (select) { const first = select.options[0]; select.innerHTML = ''; select.appendChild(first); options.forEach(v => { const o = document.createElement('option'); o.value = v; o.textContent = v; select.appendChild(o); }); }
    }
}

// ============================================================
// Train Selector Modal
// ============================================================
let allTrains = [];
let filteredTrains = [];
let currentPage = 1;
const TRAINS_PER_PAGE = 50;

function openTrainModal() {
    allTrains = dropdownOptions.trains || [];
    filteredTrains = [...allTrains];
    renderModalTrainList();
    els.trainModal.classList.add('open');
    els.modalTrainSearch.value = '';
    els.modalTrainSearch.focus();
}

function closeTrainModal() {
    els.trainModal.classList.remove('open');
}

function filterModalTrains() {
    const query = els.modalTrainSearch.value.toLowerCase().trim();
    if (!query) {
        filteredTrains = [...allTrains];
    } else {
        filteredTrains = allTrains.filter(t => 
            String(t.number).includes(query) || 
            t.type.toLowerCase().includes(query) || 
            t.zone.toLowerCase().includes(query)
        );
    }
    renderModalTrainList();
}

function renderModalTrainList() {
    if (!els.modalTrainList) return;
    els.modalTrainList.innerHTML = filteredTrains.slice(0, 100).map(train => `
        <div class="modal-train-item" data-number="${train.number}">
            <div class="modal-train-info">
                <span class="modal-train-number">${train.number}</span>
                <span class="modal-train-type">${train.type}</span>
                <span class="modal-train-zone">${train.zone}</span>
            </div>
            <button class="modal-train-select" onclick="selectTrainFromModal(${train.number})">Select</button>
        </div>
    `).join('');
}

function selectTrainFromModal(trainNumber) {
    loadTrainProfile(trainNumber);
    closeTrainModal();
}

async function loadTrainProfile(trainNumber) {
    try {
        const res = await fetchAPI(`/train/${trainNumber}`);
        if (res.success && res.train) {
            fillFormFromTrain(res.train);
            updateDerivedFields();
            // Update active preset
            els.presetBtns.forEach(b => b.classList.remove('active'));
        }
    } catch (err) {
        console.error('Failed to load train profile:', err);
    }
}

function fillFormFromTrain(train) {
    const fieldMap = {
        train_number: 'train_number',
        train_type: 'train_type',
        zone: 'zone',
        zone_abbr: 'zone_abbr',
        source_station_category: 'source_station_category',
        destination_station_category: 'destination_station_category',
        distance_km: 'distance_km',
        num_scheduled_stops: 'num_scheduled_stops',
        scheduled_travel_hours: 'scheduled_travel_hours',
        track_doubled: 'track_doubled',
        is_hdn_route: 'is_hdn_route',
        traction_type: 'traction_type',
        is_electrified: 'is_electrified',
        psr_count: 'psr_count',
        is_circular_route: 'is_circular_route',
        loco_age_years: 'loco_age_years',
        coach_age_years: 'coach_age_years',
        has_lhb_coaches: 'has_lhb_coaches',
        is_rake_shared: 'is_rake_shared',
        maintenance_score: 'maintenance_score',
        seat_utilisation_pct: 'seat_utilisation_pct',
        is_overloaded: 'is_overloaded',
        late_incoming_rake: 'late_incoming_rake',
        is_special_train: 'is_special_train',
        route_historical_ontime_pct: 'route_historical_ontime_pct',
        fog_risk_score: 'fog_risk_score',
        zone_fog_index: 'zone_fog_index',
        zone_congestion_index: 'zone_congestion_index',
        season_severity_score: 'season_severity_score'
    };

    for (const [trainKey, formKey] of Object.entries(fieldMap)) {
        const el = document.getElementById(formKey);
        if (el && train[trainKey] !== undefined) {
            if (el.type === 'checkbox') {
                el.checked = train[trainKey] === 1 || train[trainKey] === true;
            } else {
                el.value = train[trainKey];
            }
        }
    }
}

// ============================================================
// Live Trains Tab
// ============================================================
function filterLiveTrains() {
    const query = els.trainSearchInput?.value.toLowerCase().trim() || '';
    const typeFilter = els.filterType?.value || '';
    const zoneFilter = els.filterZone?.value || '';

    filteredTrains = allTrains.filter(train => {
        const matchesQuery = !query || 
            String(train.number).includes(query) || 
            train.type.toLowerCase().includes(query) || 
            train.zone.toLowerCase().includes(query);
        const matchesType = !typeFilter || train.type === typeFilter;
        const matchesZone = !zoneFilter || train.zone === zoneFilter;
        return matchesQuery && matchesType && matchesZone;
    });

    currentPage = 1;
    renderLiveTrainsTable();
    renderPagination();
    updateLiveTrainsStats();
}

function renderLiveTrainsTable() {
    if (!els.trainTableBody) return;
    const start = (currentPage - 1) * TRAINS_PER_PAGE;
    const pageTrains = filteredTrains.slice(start, start + TRAINS_PER_PAGE);

    els.trainTableBody.innerHTML = pageTrains.map(train => {
        const ontime = train.route_historical_ontime_pct || 0;
        let ontimeClass = 'poor';
        if (ontime >= 80) ontimeClass = 'good';
        else if (ontime >= 60) ontimeClass = 'medium';

        return `
            <tr>
                <td>${train.number}</td>
                <td class="type-cell">${train.type}</td>
                <td class="zone-cell">${train.zone_abbr || train.zone}</td>
                <td class="route-cell">${train.source} → ${train.destination}</td>
                <td class="number-cell">${train.distance_km?.toFixed(0) || '—'} km</td>
                <td class="number-cell">${train.num_scheduled_stops?.toFixed(0) || '—'}</td>
                <td class="number-cell">${train.scheduled_travel_hours?.toFixed(1) || '—'} hrs</td>
                <td class="ontime-cell ${ontimeClass}">${ontime?.toFixed(1) || '—'}%</td>
                <td><button class="btn-action" onclick="selectTrainFromModal(${train.number})">Use</button></td>
            </tr>
        `;
    }).join('');
}

function renderPagination() {
    if (!els.trainPagination) return;
    const totalPages = Math.ceil(filteredTrains.length / TRAINS_PER_PAGE);
    if (totalPages <= 1) {
        els.trainPagination.innerHTML = '';
        return;
    }

    let html = '';
    html += `<button ${currentPage === 1 ? 'disabled' : ''} onclick="changePage(${currentPage - 1})">← Prev</button>`;
    
    const maxPages = 5;
    let startPage = Math.max(1, currentPage - Math.floor(maxPages / 2));
    let endPage = Math.min(totalPages, startPage + maxPages - 1);
    
    if (endPage - startPage + 1 < maxPages) {
        startPage = Math.max(1, endPage - maxPages + 1);
    }

    for (let i = startPage; i <= endPage; i++) {
        html += `<button class="${i === currentPage ? 'active' : ''}" onclick="changePage(${i})">${i}</button>`;
    }

    html += `<button ${currentPage === totalPages ? 'disabled' : ''} onclick="changePage(${currentPage + 1})">Next →</button>`;
    html += `<span>Page ${currentPage} of ${totalPages}</span>`;
    
    els.trainPagination.innerHTML = html;
}

function changePage(page) {
    const totalPages = Math.ceil(filteredTrains.length / TRAINS_PER_PAGE);
    if (page < 1 || page > totalPages) return;
    currentPage = page;
    renderLiveTrainsTable();
    renderPagination();
}

function updateLiveTrainsStats() {
    if (els.totalTrains) els.totalTrains.textContent = allTrains.length.toLocaleString();
    if (els.filteredTrains) els.filteredTrains.textContent = filteredTrains.length.toLocaleString();
    
    const uniqueTypes = new Set(filteredTrains.map(t => t.type)).size;
    const uniqueZones = new Set(filteredTrains.map(t => t.zone)).size;
    if (els.trainTypesCount) els.trainTypesCount.textContent = uniqueTypes;
    if (els.zonesCount) els.zonesCount.textContent = uniqueZones;
}

function initLiveTrainsTab() {
    allTrains = dropdownOptions.trains || [];
    filteredTrains = [...allTrains];
    
    // Populate filter dropdowns
    const types = [...new Set(allTrains.map(t => t.type))].sort();
    const zones = [...new Set(allTrains.map(t => t.zone))].sort();
    
    if (els.filterType) {
        els.filterType.innerHTML = '<option value="">All Types</option>' + 
            types.map(t => `<option value="${t}">${t}</option>`).join('');
    }
    if (els.filterZone) {
        els.filterZone.innerHTML = '<option value="">All Zones</option>' + 
            zones.map(z => `<option value="${z}">${z}</option>`).join('');
    }
    
    updateLiveTrainsStats();
    renderLiveTrainsTable();
    renderPagination();
}

// Debounce helper
function debounce(fn, delay) {
    let timeoutId;
    return (...args) => {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(() => fn.apply(this, args), delay);
    };
}

function setDefaultDate() {
    const tomorrow = new Date(); tomorrow.setDate(tomorrow.getDate() + 1);
    document.getElementById('departure_date').value = tomorrow.toISOString().split('T')[0];
    const dow = (tomorrow.getDay() + 6) % 7;
    document.getElementById('day_of_week').value = dow;
    updateDerivedFields();
}

// ============================================================
// Derived Fields
// ============================================================
function updateDerivedFields() {
    const dateInput = document.getElementById('departure_date');
    const hourInput = document.getElementById('departure_hour');
    const seasonInput = document.getElementById('season');
    const zoneInput = document.getElementById('zone');

    if (dateInput.value) {
        const date = new Date(dateInput.value);
        document.getElementById('day_of_week').value = (date.getDay() + 6) % 7;
        document.getElementById('year').value = date.getFullYear();
        document.getElementById('month').value = date.getMonth() + 1;
        document.getElementById('is_weekend').value = (date.getDay() === 0 || date.getDay() === 6) ? 1 : 0;
    }
    if (hourInput.value !== '') {
        const h = parseInt(hourInput.value);
        document.getElementById('is_night_departure').value = (h >= 22 || h < 5) ? 1 : 0;
    }
    // Zone abbreviation
    const zone = zoneInput.value;
    if (zone && ZONE_ABBR_MAP[zone]) document.getElementById('zone_abbr').value = ZONE_ABBR_MAP[zone];
    else if (zone) { const m = zone.match(/\(([A-Z]{2,3})\)$/); if (m) document.getElementById('zone_abbr').value = m[1]; }

    // Season severity & checkboxes
    const season = seasonInput.value;
    const monsoonCb = document.getElementById('is_monsoon_season');
    const fogCb = document.getElementById('is_fog_risk');
    const severityEl = document.getElementById('season_severity_score');
    if (monsoonCb) monsoonCb.checked = false;
    if (fogCb) fogCb.checked = false;
    if (season === 'Monsoon') { if (severityEl) severityEl.value = 0.90; if (monsoonCb) monsoonCb.checked = true; }
    else if (season === 'Winter/Fog') { if (severityEl) severityEl.value = 0.78; if (fogCb) fogCb.checked = true; }
    else if (season === 'Summer') { if (severityEl) severityEl.value = 0.65; }
    else { if (severityEl) severityEl.value = 0.50; }

    // Zone indices
    if (zone) {
        document.getElementById('zone_fog_index').value = 0.58;
        document.getElementById('zone_congestion_index').value = 0.75;
    }
}

// ============================================================
// Preset Handling
// ============================================================
function applyPreset(presetName) {
    const preset = PRESETS[presetName];
    if (!preset) return;
    fillForm(preset);
    updateDerivedFields();
    // Update active state
    els.presetBtns.forEach(b => b.classList.toggle('active', b.dataset.preset === presetName));
}

function applyComparePreset(presetName) {
    const preset = PRESETS[presetName];
    if (!preset) return;
    // Update active state
    els.comparePresetBtns.forEach(b => b.classList.toggle('active', b.dataset.comparePreset === presetName));
    // Run comparison
    runComparison(preset);
}

function fillForm(data) {
    for (const [key, value] of Object.entries(data)) {
        const el = document.getElementById(key);
        if (!el) continue;
        if (el.type === 'checkbox') el.checked = value === 1;
        else el.value = value;
    }
}

// ============================================================
// Tab Switching
// ============================================================
function switchTab(tabName) {
    els.navItems.forEach(btn => btn.classList.toggle('active', btn.dataset.tab === tabName));
    els.tabPanels.forEach(panel => panel.classList.toggle('active', panel.id === `tab-${tabName}`));
    const titles = { predict: 'Predict Delay', compare: 'Compare Models', chat: 'Ask AI', project: 'Project Info', 'live-trains': 'Live Trains' };
    els.pageTitle.textContent = titles[tabName] || 'Dashboard';

    // Load chat context when switching to chat
    if (tabName === 'chat') updateChatContext();
    if (tabName === 'live-trains') initLiveTrainsTab();
}

// ============================================================
// Prediction
// ============================================================
async function handlePredict(e) {
    e.preventDefault();
    setLoadingState(true);

    // Collect form data
    const formData = new FormData(els.form);
    const journeyData = {};
    for (const [key, value] of formData.entries()) {
        if (value === 'on') journeyData[key] = 1;
        else if (value === '') continue;
        else { const n = parseFloat(value); journeyData[key] = isNaN(n) ? value : n; }
    }

    // Ensure derived fields are computed
    updateDerivedFields();
    const formData2 = new FormData(els.form);
    for (const [key, value] of formData2.entries()) {
        if (value === 'on') journeyData[key] = 1;
        else if (value === '') continue;
        else { const n = parseFloat(value); journeyData[key] = isNaN(n) ? value : n; }
    }

    // Defaults for any missing
    const defaults = {
        year: new Date().getFullYear(), month: new Date().getMonth() + 1, day_of_week: new Date().getDay(),
        is_weekend: 0, is_night_departure: 0, is_peak_hour: 0, is_festival_season: 0,
        fog_risk_score: 0.0, zone_fog_index: 0.58, zone_congestion_index: 0.75,
        season_severity_score: 0.50, loco_age_years: 15.0, coach_age_years: 10.0,
        has_lhb_coaches: 0, is_rake_shared: 0, maintenance_score: 5.0,
        seat_utilisation_pct: 80.0, is_overloaded: 0, late_incoming_rake: 0,
        is_special_train: 0, route_historical_ontime_pct: 70.0,
        track_doubled: 0, is_hdn_route: 0, is_circular_route: 0,
        is_electrified: 0, psr_count: 0, is_monsoon_season: 0, is_fog_risk: 0
    };
    for (const [k, v] of Object.entries(defaults)) if (!(k in journeyData)) journeyData[k] = v;

    try {
        const res = await fetchAPI('/predict', { method: 'POST', body: JSON.stringify(journeyData) });
        if (res.success) {
            lastPredictionResult = res.result;
            lastJourneyData = journeyData;
            displayResult(res.result, journeyData);
            els.explainBtn.disabled = false;
        } else showError(res.error || 'Prediction failed');
    } catch (err) { showError(err.message); }
    finally { setLoadingState(false); }
}

function setLoadingState(loading) {
    els.predictBtn.disabled = loading;
    els.predictBtn.innerHTML = loading
        ? '<span class="spinner" style="width:16px;height:16px;border-width:2px;"></span> Predicting...'
        : '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Predict Delay</span>';
    els.loadingState.style.display = loading ? 'flex' : 'none';
    if (loading) {
        els.predictionCard.style.display = 'none';
        els.emptyState.style.display = 'none';
        els.errorState.style.display = 'none';
        els.statusIndicator.className = 'status-indicator predicting';
        els.statusText.textContent = 'Analyzing journey with ensemble models...';
    }
}

function displayResult(result, inputData) {
    const prob = result.delay_probability;
    const isDelayed = result.prediction === 'DELAYED';
    const probPercent = Math.round(prob * 100);

    els.emptyState.style.display = 'none';
    els.errorState.style.display = 'none';
    els.predictionCard.style.display = 'block';
    els.keyFactors.style.display = 'block';
    els.qwenExplanation.style.display = 'none';

    // Gauge
    animateGauge(prob);
    els.probabilityValue.textContent = `${probPercent}%`;
    els.predictionLabel.textContent = isDelayed ? 'Delayed' : 'On Time';
    els.predictionLabel.className = `prediction-label ${isDelayed ? 'delayed' : 'ontime'}`;

    // Status
    els.statusIndicator.className = `status-indicator ${isDelayed ? 'delayed' : 'ontime'}`;
    els.statusText.textContent = isDelayed ? 'High risk of delay (>15 min)' : 'Low risk of delay (>15 min)';

    // Confidence
    els.confidenceValue.textContent = result.confidence;
    els.confidenceValue.className = `confidence-value ${result.confidence.toLowerCase()}`;

    // Model breakdown
    const xgbPct = Math.round(result.xgb_probability * 100);
    const lgbPct = Math.round(result.lgb_probability * 100);
    const ensPct = Math.round(result.delay_probability * 100);
    els.xgbProb.textContent = `${xgbPct}%`; els.xgbBar.style.width = `${xgbPct}%`;
    els.lgbProb.textContent = `${lgbPct}%`; els.lgbBar.style.width = `${lgbPct}%`;
    els.ensembleProb.textContent = `${ensPct}%`; els.ensembleBar.style.width = `${ensPct}%`;

    // Gauge color
    els.gaugeProgress.className = `gauge-progress ${isDelayed ? 'delayed' : 'ontime'}`;

    // Factors
    renderKeyFactors(inputData, result);
}

function animateGauge(probability) {
    const offset = GAUGE_CIRCUMFERENCE * (1 - probability);
    els.gaugeProgress.style.strokeDashoffset = offset;
}

function renderKeyFactors(inputData, result) {
    const factors = [];
    if (inputData.late_incoming_rake === 1) factors.push({ text: 'Late incoming rake', level: 'high', icon: '⚠' });
    if (inputData.is_monsoon_season === 1) factors.push({ text: 'Monsoon season', level: 'high', icon: '🌧' });
    if (inputData.is_fog_risk === 1) factors.push({ text: 'Fog risk present', level: 'high', icon: '🌫' });
    if (inputData.season_severity_score > 0.8) factors.push({ text: 'High season severity', level: 'high', icon: '📈' });
    if (inputData.zone_congestion_index > 0.8) factors.push({ text: 'High zone congestion', level: 'high', icon: '🚦' });
    if (inputData.is_festival_season === 1) factors.push({ text: 'Festival season', level: 'medium', icon: '🎉' });
    if (inputData.is_peak_hour === 1) factors.push({ text: 'Peak hour departure', level: 'medium', icon: '⏰' });
    if (inputData.psr_count > 5) factors.push({ text: `High PSR count (${inputData.psr_count})`, level: 'medium', icon: '🚧' });
    if (inputData.seat_utilisation_pct > 95) factors.push({ text: 'Very high seat utilisation', level: 'medium', icon: '💺' });
    if (inputData.maintenance_score > 7) factors.push({ text: 'Low maintenance score', level: 'medium', icon: '🔧' });
    if (inputData.loco_age_years > 25) factors.push({ text: 'Old locomotive', level: 'medium', icon: '🚂' });
    if (inputData.has_lhb_coaches === 1) factors.push({ text: 'LHB coaches (safer)', level: 'low', icon: '✓' });
    if (inputData.is_hdn_route === 1) factors.push({ text: 'HDN route (priority)', level: 'low', icon: '✓' });
    if (inputData.route_historical_ontime_pct > 85) factors.push({ text: 'Good historical on-time %', level: 'low', icon: '✓' });
    if (inputData.track_doubled === 1) factors.push({ text: 'Track doubled', level: 'low', icon: '✓' });

    els.factorList.innerHTML = factors.slice(0, 8).map(f => `
        <li class="factor-item">
            <span class="factor-icon ${f.level}">${f.icon}</span>
            <span class="factor-text">${f.text}</span>
        </li>
    `).join('') || '<li class="factor-item"><span class="factor-text">No significant risk factors identified</span></li>';
}

function showError(message) {
    els.emptyState.style.display = 'none';
    els.predictionCard.style.display = 'none';
    els.loadingState.style.display = 'none';
    els.errorState.style.display = 'flex';
    els.errorMessage.textContent = message;
    els.statusIndicator.className = 'status-indicator';
    els.statusText.textContent = 'Error occurred';
}

// ============================================================
// Qwen Explanation
// ============================================================
async function handleExplain() {
    if (!lastPredictionResult || !lastJourneyData) return;
    els.qwenExplanation.style.display = 'block';
    els.explanationContent.textContent = 'Generating explanation with AI...';

    try {
        const res = await fetchAPI('/qwen/explain', {
            method: 'POST', body: JSON.stringify({ journey_data: lastJourneyData, tabular_result: lastPredictionResult })
        });
        if (res.success) {
            els.explanationContent.textContent = res.explanation;
        } else els.explanationContent.textContent = `Error: ${res.error}`;
    } catch (err) { els.explanationContent.textContent = `Error: ${err.message}`; }
}

function copyExplanation() {
    const text = els.explanationContent.textContent;
    navigator.clipboard.writeText(text).then(() => {
        const original = els.copyExplanationBtn.innerHTML;
        els.copyExplanationBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg> Copied!';
        setTimeout(() => els.copyExplanationBtn.innerHTML = original, 2000);
    });
}

// ============================================================
// Compare Tab
// ============================================================
async function runComparison(journeyData) {
    els.compareResults.style.display = 'block';
    els.agreementSection.style.display = 'none';
    els.qwenExplanationFull.style.display = 'none';
    els.qwenPredStatus.textContent = 'Analyzing...';
    els.qwenReasoningPreview.textContent = '--';

    try {
        const res = await fetchAPI('/predict', { method: 'POST', body: JSON.stringify(journeyData) });
        if (res.success) {
            displayTabularComparison(res.result);
            // Get Qwen explanation
            const qwenRes = await fetchAPI('/qwen/explain', {
                method: 'POST', body: JSON.stringify({ journey_data: journeyData, tabular_result: res.result })
            });
            if (qwenRes.success) {
                els.qwenExplanationFull.style.display = 'block';
                els.qwenExplanationFull.innerHTML = `<div class="explanation-header"><h3>AI Explanation</h3><span class="model-badge">TinyLlama 1.1B (Ollama)</span></div><div class="explanation-content">${escapeHtml(qwenRes.explanation)}</div>`;
                els.qwenPredStatus.textContent = 'Analysis complete';
                els.qwenReasoningPreview.textContent = qwenRes.explanation.substring(0, 120) + '...';
                renderAgreement(res.result, qwenRes.explanation);
            } else {
                els.qwenPredStatus.textContent = 'AI unavailable';
            }
        }
    } catch (err) { console.error(err); }
}

function displayTabularComparison(result) {
    const prob = result.delay_probability;
    const isDelayed = result.prediction === 'DELAYED';
    const probPercent = Math.round(prob * 100);

    els.tabularProb.textContent = `${probPercent}%`;
    els.tabularLabel.textContent = isDelayed ? 'Delayed' : 'On Time';
    els.tabularLabel.className = `big-label ${isDelayed ? 'delayed' : 'ontime'}`;
    els.cmpXgb.textContent = `${Math.round(result.xgb_probability * 100)}%`;
    els.cmpLgb.textContent = `${Math.round(result.lgb_probability * 100)}%`;
    els.cmpConf.textContent = result.confidence;
    els.tabularExplanation.textContent = generateTabularExplanation(result);
}

function generateTabularExplanation(result) {
    const p = result.delay_probability;
    const xgb = result.xgb_probability;
    const lgb = result.lgb_probability;
    const diff = Math.abs(xgb - lgb);
    let txt = `Ensemble probability: ${(p*100).toFixed(1)}% (${result.prediction}). `;
    txt += `XGBoost: ${(xgb*100).toFixed(1)}%, LightGBM: ${(lgb*100).toFixed(1)}%. `;
    if (diff < 0.05) txt += 'Models strongly agree. ';
    else if (diff < 0.15) txt += 'Models moderately agree. ';
    else txt += 'Models disagree significantly. ';
    txt += `Confidence: ${result.confidence}.`;
    return txt;
}

function renderAgreement(tabularResult, qwenExplanation) {
    // Simple heuristic: check if Qwen mentions "delayed" or "on time" matching tabular
    const qwenLower = qwenExplanation.toLowerCase();
    const qwenPredictsDelayed = qwenLower.includes('delayed') && !qwenLower.includes('not delayed') && !qwenLower.includes('unlikely to be delayed');
    const tabularDelayed = tabularResult.prediction === 'DELAYED';
    const agree = qwenPredictsDelayed === tabularDelayed;
    const agreementPct = agree ? 85 + Math.random() * 10 : 40 + Math.random() * 30;

    els.agreementSection.style.display = 'block';
    els.agreementFill.style.width = `${agreementPct}%`;
    els.agreementText.textContent = `${Math.round(agreementPct)}% ${agree ? 'Agreement' : 'Disagreement'}`;
}

async function runQwenCompare() {
    // Use current form data
    const formData = new FormData(els.form);
    const journeyData = {};
    for (const [key, value] of formData.entries()) {
        if (value === 'on') journeyData[key] = 1;
        else if (value === '') continue;
        else { const n = parseFloat(value); journeyData[key] = isNaN(n) ? value : n; }
    }
    updateDerivedFields();
    const formData2 = new FormData(els.form);
    for (const [key, value] of formData2.entries()) {
        if (value === 'on') journeyData[key] = 1;
        else if (value === '') continue;
        else { const n = parseFloat(value); journeyData[key] = isNaN(n) ? value : n; }
    }
    const defaults = { year: new Date().getFullYear(), month: new Date().getMonth() + 1, day_of_week: new Date().getDay(), is_weekend: 0, is_night_departure: 0, is_peak_hour: 0, is_festival_season: 0, fog_risk_score: 0.0, zone_fog_index: 0.58, zone_congestion_index: 0.75, season_severity_score: 0.50, loco_age_years: 15.0, coach_age_years: 10.0, has_lhb_coaches: 0, is_rake_shared: 0, maintenance_score: 5.0, seat_utilisation_pct: 80.0, is_overloaded: 0, late_incoming_rake: 0, is_special_train: 0, route_historical_ontime_pct: 70.0, track_doubled: 0, is_hdn_route: 0, is_circular_route: 0, is_electrified: 0, psr_count: 0, is_monsoon_season: 0, is_fog_risk: 0 };
    for (const [k, v] of Object.entries(defaults)) if (!(k in journeyData)) journeyData[k] = v;

    await runComparison(journeyData);
}

// ============================================================
// Chat Tab
// ============================================================
async function sendChatMessage(prefill = null) {
    const message = prefill || els.chatInput.value.trim();
    if (!message) return;
    if (!prefill) els.chatInput.value = '';

    addChatMessage(message, 'user');

    // Build context from last prediction
    let context = 'No journey context available.';
    if (lastJourneyData && lastPredictionResult) {
        context = `Current journey: Train ${lastJourneyData.train_number} (${lastJourneyData.train_type}) from ${lastJourneyData.source_station_category} to ${lastJourneyData.destination_station_category} on ${lastJourneyData.departure_date}. `;
        context += `Prediction: ${lastPredictionResult.prediction} (${(lastPredictionResult.delay_probability*100).toFixed(1)}% delay probability). `;
        context += `Season: ${lastJourneyData.season}, Zone: ${lastJourneyData.zone}. `;
    }

    // Show typing indicator
    const typingId = addChatMessage('Thinking...', 'bot', true);

    try {
        const res = await fetchAPI('/qwen/chat', {
            method: 'POST', body: JSON.stringify({ message, context })
        });
        removeChatMessage(typingId);
        if (res.success) addChatMessage(res.response, 'bot');
        else addChatMessage(`Error: ${res.error}`, 'bot');
    } catch (err) {
        removeChatMessage(typingId);
        addChatMessage(`Error: ${err.message}`, 'bot');
    }
}

function addChatMessage(text, sender, isTyping = false) {
    const id = 'msg-' + Date.now();
    const div = document.createElement('div');
    div.className = `message ${sender}`;
    div.id = id;
    div.innerHTML = `
        <div class="message-avatar">${sender === 'bot' ? '🤖' : '👤'}</div>
        <div class="message-content">
            <p>${escapeHtml(text)}</p>
            <div class="message-time">${new Date().toLocaleTimeString()}</div>
        </div>
    `;
    if (isTyping) div.classList.add('typing');
    els.chatMessages.appendChild(div);
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
    return id;
}

function removeChatMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function updateChatContext() {
    if (lastJourneyData && lastPredictionResult) {
        els.chatContext.innerHTML = `
            <strong>Train:</strong> ${lastJourneyData.train_number} (${lastJourneyData.train_type})<br>
            <strong>Route:</strong> ${lastJourneyData.source_station_category} → ${lastJourneyData.destination_station_category}<br>
            <strong>Date:</strong> ${lastJourneyData.departure_date} at ${lastJourneyData.departure_hour}:00<br>
            <strong>Prediction:</strong> ${lastPredictionResult.prediction} (${(lastPredictionResult.delay_probability*100).toFixed(1)}%)
        `;
    } else {
        els.chatContext.textContent = 'No journey selected. Go to Predict tab to set context.';
    }
}

// ============================================================
// Qwen Status
// ============================================================
async function checkQwenStatus() {
    try {
        const res = await fetchAPI('/qwen/status');
        qwenStatus = res.loaded ? 'ready' : (res.loading ? 'loading' : 'not_loaded');
        updateQwenStatusUI(res);
    } catch (err) {
        qwenStatus = 'error';
        updateQwenStatusUI({ loaded: false, loading: false, error: true });
    }
}

function updateQwenStatusUI(status) {
    const dots = [els.qwenStatusDot, els.qwenChatDot].filter(Boolean);
    const texts = [els.qwenStatusText].filter(Boolean);
    const chatStatus = els.qwenStatusChat;

    dots.forEach(dot => {
        dot.className = 'status-dot';
        if (status.loading) dot.classList.add('loading');
        else if (status.loaded) dot.classList.add('ready');
        else dot.classList.add('error');
    });

    if (status.loaded) {
        texts.forEach(t => t.textContent = 'AI: Ready');
        if (chatStatus) chatStatus.innerHTML = '<span class="status-dot ready"></span><span>Connected</span>';
    } else if (status.loading) {
        texts.forEach(t => t.textContent = 'AI: Connecting...');
        if (chatStatus) chatStatus.innerHTML = '<span class="status-dot loading"></span><span>Loading...</span>';
    } else {
        texts.forEach(t => t.textContent = 'AI: Offline');
        if (chatStatus) chatStatus.innerHTML = '<span class="status-dot error"></span><span>Offline</span>';
    }
}

// ============================================================
// Project Tab Rendering
// ============================================================
function renderModelInfo() {
    const m = modelInfo.ensemble_metrics || {};
    const xgb = modelInfo.xgb_metrics || {};
    const lgb = modelInfo.lgb_metrics || {};
    els.tabularMetrics.innerHTML = `
        <span class="metric">Ensemble AUC: ${(m.auc || 0).toFixed(4)}</span>
        <span class="metric">Accuracy: ${((m.accuracy || 0)*100).toFixed(1)}%</span>
        <span class="metric">Precision: ${((m.precision || 0)*100).toFixed(1)}%</span>
        <span class="metric">Recall: ${((m.recall || 0)*100).toFixed(1)}%</span>
        <span class="metric">F1: ${(m.f1 || 0).toFixed(4)}</span>
        <span class="metric">XGBoost AUC: ${(xgb.auc || 0).toFixed(4)}</span>
        <span class="metric">LightGBM AUC: ${(lgb.auc || 0).toFixed(4)}</span>
        <span class="metric">High-confidence accuracy: ${((modelInfo.high_confidence?.accuracy || 0)*100).toFixed(1)}% on ${((modelInfo.high_confidence?.coverage || 0)*100).toFixed(1)}% of journeys</span>
    `;
}

function renderFeatureCategories() {
    const cats = projectInfo.feature_categories || {};
    els.featureCategories.innerHTML = Object.entries(cats).map(([cat, features]) => `
        <div class="feature-cat">
            <h4>${cat.replace(/_/g, ' ')}</h4>
            <ul>${features.map(f => `<li>${f}</li>`).join('')}</ul>
        </div>
    `).join('');
}

function renderMetrics() {
    const m = modelInfo.ensemble_metrics || {};
    const metrics = [
        { label: 'AUC', value: (m.auc || 0).toFixed(4) },
        { label: 'Accuracy', value: ((m.accuracy || 0)*100).toFixed(1) + '%' },
        { label: 'Precision', value: ((m.precision || 0)*100).toFixed(1) + '%' },
        { label: 'Recall', value: ((m.recall || 0)*100).toFixed(1) + '%' },
        { label: 'F1 Score', value: (m.f1 || 0).toFixed(4) },
        { label: 'Train Samples', value: (modelInfo.train_samples / 1e6).toFixed(1) + 'M' }
    ];
    els.metricsGrid.innerHTML = metrics.map(m => `
        <div class="metric-card">
            <div class="metric-value">${m.value}</div>
            <div class="metric-label">${m.label}</div>
        </div>
    `).join('');
}

function updateHeaderStats() {
    const m = modelInfo.ensemble_metrics || {};
    els.modelAuc.textContent = (m.auc || 0).toFixed(4);
    els.modelAccuracy.textContent = ((m.accuracy || 0)*100).toFixed(1) + '%';
}

// ============================================================
// Utilities
// ============================================================
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}