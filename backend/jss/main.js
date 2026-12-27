/* ==========================================================================
   BrainHealth — Frontend Application Logic
   Pure Vanilla JavaScript + Bootstrap 5.3
   Handles: MRI Upload/Validation, Radiology Viewer Controls,
            Flask API / Demo Preview Analysis, Class Modals,
            Session History (localStorage), and Report Export
   ========================================================================== */

(() => {
    'use strict';

    // Matches backend/app.py output index order
    const CLASS_LABELS = ['Pituitary', 'No Tumor', 'Meningioma', 'Glioma'];
    const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB
    const ALLOWED_TYPES = ['image/png', 'image/jpeg', 'image/webp'];
    const STORAGE_KEY_HISTORY = 'brainhealth_scan_history_v1';
    const STORAGE_KEY_SETTINGS = 'brainhealth_api_settings_v1';
    const SAMPLE_MRI_PATH = 'static/brainTumor.jpg';

    // Clinical reference metadata for each Keras model class
    const CLASS_INFO = {
        'Glioma': {
            severity: 'danger',
            badgeText: 'High Priority',
            barColor: '#dc2626',
            displayLabel: 'Tumor: Glioma',
            overview: 'Gliomas originate in the brain’s glial cells, which support and nourish neurons. Because they can infiltrate surrounding tissue, prompt specialist evaluation is important.',
            features: [
                'Often appears within cerebral hemispheres, brainstem, or optic pathways',
                'May show irregular borders, heterogeneous contrast enhancement, or surrounding edema',
                'Requires full multi-sequence MRI (T1, T2, FLAIR, contrast) for clinical grading'
            ],
            description: 'The screening pattern resembles features associated with a glial-cell mass lesion inside the brain parenchyma.',
            nextStep: 'Arrange prompt review with a neuroradiologist or neuro-oncology team for confirmatory multi-sequence imaging.'
        },
        'Meningioma': {
            severity: 'warning',
            badgeText: 'Review Required',
            barColor: '#d97706',
            displayLabel: 'Tumor: Meningioma',
            overview: 'Meningiomas develop in the meninges—the protective membranes enveloping the brain and spinal cord. Most are slow-growing and well-demarcated.',
            features: [
                'Typically located along the outer surface of the brain or dural folds',
                'Frequently demonstrates sharp, rounded boundaries and homogeneous enhancement',
                'May exert gentle pressure on adjacent structures depending on size and location'
            ],
            description: 'The screening pattern aligns with characteristics often seen in well-defined extra-axial meningeal lesions.',
            nextStep: 'Schedule a follow-up radiology read and neurological consultation to determine whether observation or treatment is appropriate.'
        },
        'Pituitary': {
            severity: 'warning',
            badgeText: 'Review Required',
            barColor: '#0284c7',
            displayLabel: 'Tumor: Pituitary',
            overview: 'Pituitary tumors (commonly pituitary adenomas) grow inside the pituitary gland at the base of the skull. Many are benign and manageable once identified.',
            features: [
                'Centered in the sellar or suprasellar region at the base of the brain',
                'Larger lesions can sit close to the optic chiasm and affect peripheral vision',
                'Often evaluated alongside endocrine blood panels for hormone balance'
            ],
            description: 'The screening pattern corresponds to focal features typical of the sellar / pituitary gland region.',
            nextStep: 'Consult a neurologist or endocrinologist for dedicated pituitary-protocol MRI and baseline hormonal evaluation.'
        },
        'No Tumor': {
            severity: 'success',
            badgeText: 'Baseline Clear',
            barColor: '#059669',
            displayLabel: 'No Tumor',
            overview: 'A "No Tumor" classification indicates that the submitted MRI slice does not show prominent features of glioma, meningioma, or pituitary mass lesions.',
            features: [
                'Balanced left-to-right hemisphere symmetry across visible structures',
                'No obvious focal mass effect or high-contrast tumor signature detected',
                'Single-slice screening cannot rule out every subtle or non-tumor condition'
            ],
            description: 'No abnormal mass pattern matching the three trained tumor categories was flagged on this scan.',
            nextStep: 'If clinical symptoms persist, continue working with a licensed physician and have the complete MRI study reviewed.'
        }
    };

    const DEFAULT_LIVE_ENDPOINT = window.location.protocol.startsWith('http')
        ? `${window.location.origin}/api/predict`
        : 'http://127.0.0.1:5000/api/predict';

    // Application State
    const state = {
        file: null,
        imageDataUrl: null,
        fileName: '',
        fileSizeBytes: 0,
        naturalWidth: 0,
        naturalHeight: 0,
        isSample: false,
        analyzing: false,
        currentResult: null,
        modelInputSize: [128, 128],
        viewer: {
            zoom: 100,
            brightness: 100,
            contrast: 100,
            grayscale: false,
            invert: false
        },
        settings: loadSettings(),
        history: loadHistory()
    };

    // DOM Cache
    const els = {
        // Nav & status
        navStatusDot: document.getElementById('navStatusDot'),
        navStatusLabel: document.getElementById('navStatusLabel'),
        workspaceModePill: document.getElementById('workspaceModePill'),
        workspaceModeText: document.getElementById('workspaceModeText'),
        footerYear: document.getElementById('footerYear'),

        // Upload & Viewer
        mriFileInput: document.getElementById('mriFileInput'),
        dropZone: document.getElementById('dropZone'),
        viewerWrapper: document.getElementById('viewerWrapper'),
        mriPreviewImg: document.getElementById('mriPreviewImg'),
        scanLaser: document.getElementById('scanLaser'),
        hudFileName: document.getElementById('hudFileName'),
        hudDimensions: document.getElementById('hudDimensions'),
        hudZoomLabel: document.getElementById('hudZoomLabel'),
        loadSampleBtn: document.getElementById('loadSampleBtn'),
        heroSampleBtn: document.getElementById('heroSampleBtn'),
        replaceScanBtn: document.getElementById('replaceScanBtn'),
        uploadAlert: document.getElementById('uploadAlert'),
        uploadAlertText: document.getElementById('uploadAlertText'),

        // Controls
        zoomRange: document.getElementById('zoomRange'),
        brightnessRange: document.getElementById('brightnessRange'),
        contrastRange: document.getElementById('contrastRange'),
        zoomValue: document.getElementById('zoomValue'),
        brightnessValue: document.getElementById('brightnessValue'),
        contrastValue: document.getElementById('contrastValue'),
        toggleGrayscaleBtn: document.getElementById('toggleGrayscaleBtn'),
        toggleInvertBtn: document.getElementById('toggleInvertBtn'),
        resetViewerBtn: document.getElementById('resetViewerBtn'),

        // Analyze button
        analyzeBtn: document.getElementById('analyzeBtn'),
        analyzeSpinner: document.getElementById('analyzeSpinner'),
        analyzeIcon: document.getElementById('analyzeIcon'),
        analyzeBtnText: document.getElementById('analyzeBtnText'),
        readyStatusText: document.getElementById('readyStatusText'),

        // Results panel
        reportScanId: document.getElementById('reportScanId'),
        resultIdleState: document.getElementById('resultIdleState'),
        resultLoadingState: document.getElementById('resultLoadingState'),
        resultReadyState: document.getElementById('resultReadyState'),
        analysisStepLabel: document.getElementById('analysisStepLabel'),
        resultSourceBanner: document.getElementById('resultSourceBanner'),
        resultSourceText: document.getElementById('resultSourceText'),
        verdictBox: document.getElementById('verdictBox'),
        verdictKicker: document.getElementById('verdictKicker'),
        verdictLabel: document.getElementById('verdictLabel'),
        verdictTimestamp: document.getElementById('verdictTimestamp'),
        verdictConfidence: document.getElementById('verdictConfidence'),
        probabilityBars: document.getElementById('probabilityBars'),
        clinicalDescription: document.getElementById('clinicalDescription'),
        clinicalNextStep: document.getElementById('clinicalNextStep'),
        downloadReportBtn: document.getElementById('downloadReportBtn'),
        printReportBtn: document.getElementById('printReportBtn'),
        newScanBtn: document.getElementById('newScanBtn'),

        // History
        historyPanel: document.getElementById('historyPanel'),
        historyCount: document.getElementById('historyCount'),
        historyList: document.getElementById('historyList'),
        clearHistoryBtn: document.getElementById('clearHistoryBtn'),

        // Class Detail Modal
        classDetailModal: document.getElementById('classDetailModal'),
        modalClassBadge: document.getElementById('modalClassBadge'),
        classDetailModalLabel: document.getElementById('classDetailModalLabel'),
        modalClassOverview: document.getElementById('modalClassOverview'),
        modalClassFeatures: document.getElementById('modalClassFeatures'),
        modalClassGuidance: document.getElementById('modalClassGuidance'),

        // API Settings Modal
        apiSettingsModal: document.getElementById('apiSettingsModal'),
        modeDemo: document.getElementById('modeDemo'),
        modeLive: document.getElementById('modeLive'),
        apiUrlGroup: document.getElementById('apiUrlGroup'),
        apiEndpointInput: document.getElementById('apiEndpointInput'),
        testApiBtn: document.getElementById('testApiBtn'),
        apiTestFeedback: document.getElementById('apiTestFeedback'),
        saveApiSettingsBtn: document.getElementById('saveApiSettingsBtn'),

        // Support Form
        supportForm: document.getElementById('supportForm'),
        supportSuccessAlert: document.getElementById('supportSuccessAlert'),
        supportSuccessText: document.getElementById('supportSuccessText'),
        supportErrorAlert: document.getElementById('supportErrorAlert'),
        supportErrorText: document.getElementById('supportErrorText'),
        heroInputSize: document.getElementById('heroInputSize'),
        viewerTargetSpec: document.getElementById('viewerTargetSpec'),
        stepTargetSize: document.getElementById('stepTargetSize')
    };

    // Bootstrap modal instances
    let classModalInstance = null;
    let apiModalInstance = null;

    // ----------------------------------------------------------------------
    // Initialization
    // ----------------------------------------------------------------------
    function init() {
        if (els.footerYear) {
            els.footerYear.textContent = new Date().getFullYear();
        }
        if (window.bootstrap) {
            classModalInstance = new bootstrap.Modal(els.classDetailModal);
            apiModalInstance = new bootstrap.Modal(els.apiSettingsModal);
        }

        syncModeUI();
        renderHistory();
        bindEvents();
        autoDetectBackend();
    }

    // Automatically detect same-origin (or local) Flask backend via /api/health
    async function autoDetectBackend() {
        const candidates = [];
        if (window.location.protocol.startsWith('http')) {
            candidates.push({
                healthUrl: `${window.location.origin}/api/health`,
                predictUrl: `${window.location.origin}/api/predict`
            });
        }
        if (state.settings.mode === 'live' && state.settings.endpoint) {
            candidates.unshift({
                healthUrl: deriveHealthUrl(state.settings.endpoint),
                predictUrl: state.settings.endpoint
            });
        }

        for (const candidate of candidates) {
            try {
                const controller = new AbortController();
                const timer = setTimeout(() => controller.abort(), 3500);
                const res = await fetch(candidate.healthUrl, { signal: controller.signal });
                clearTimeout(timer);
                if (!res.ok) continue;

                const data = await res.json();
                if (data && data.model_loaded) {
                    if (Array.isArray(data.input_size) && data.input_size.length === 2) {
                        state.modelInputSize = data.input_size;
                        updateInputSizeLabels();
                    }
                    state.settings = { mode: 'live', endpoint: candidate.predictUrl };
                    try {
                        localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(state.settings));
                    } catch {
                        // Ignore
                    }
                    syncModeUI();
                    return;
                }
            } catch {
                // Backend not reachable at this candidate; continue safely
            }
        }
    }

    function updateInputSizeLabels() {
        const [w, h] = state.modelInputSize;
        const text = `${w}×${h}`;
        if (els.heroInputSize) els.heroInputSize.textContent = text;
        if (els.viewerTargetSpec) els.viewerTargetSpec.textContent = `Target: ${text} RGB`;
        if (els.stepTargetSize) els.stepTargetSize.textContent = text;
    }

    function deriveHealthUrl(predictUrl) {
        try {
            const u = new URL(predictUrl, window.location.href);
            return `${u.origin}/api/health`;
        } catch {
            return '/api/health';
        }
    }

    // ----------------------------------------------------------------------
    // Event Bindings
    // ----------------------------------------------------------------------
    function bindEvents() {
        // Drop zone click & keyboard
        els.dropZone.addEventListener('click', () => els.mriFileInput.click());
        els.dropZone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                els.mriFileInput.click();
            }
        });

        // Drag and drop events
        ['dragenter', 'dragover'].forEach((evt) => {
            els.dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                els.dropZone.classList.add('drag-over');
            });
        });

        ['dragleave', 'drop'].forEach((evt) => {
            els.dropZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                els.dropZone.classList.remove('drag-over');
            });
        });

        els.dropZone.addEventListener('drop', (e) => {
            const files = e.dataTransfer?.files;
            if (files && files.length > 0) {
                handleSelectedFile(files[0]);
            }
        });

        els.mriFileInput.addEventListener('change', (e) => {
            const file = e.target.files?.[0];
            if (file) {
                handleSelectedFile(file);
            }
        });

        // Replace / Reset scan
        els.replaceScanBtn.addEventListener('click', () => els.mriFileInput.click());
        els.newScanBtn.addEventListener('click', resetWorkspace);

        // Load sample MRI buttons
        els.loadSampleBtn.addEventListener('click', loadSampleScan);
        els.heroSampleBtn.addEventListener('click', () => {
            document.getElementById('detect')?.scrollIntoView({ behavior: 'smooth' });
            setTimeout(() => loadSampleScan(), 300);
        });

        // Radiology viewer sliders & toggles
        els.zoomRange.addEventListener('input', (e) => {
            state.viewer.zoom = Number(e.target.value);
            applyViewerFilters();
        });
        els.brightnessRange.addEventListener('input', (e) => {
            state.viewer.brightness = Number(e.target.value);
            applyViewerFilters();
        });
        els.contrastRange.addEventListener('input', (e) => {
            state.viewer.contrast = Number(e.target.value);
            applyViewerFilters();
        });
        els.toggleGrayscaleBtn.addEventListener('click', () => {
            state.viewer.grayscale = !state.viewer.grayscale;
            els.toggleGrayscaleBtn.classList.toggle('active', state.viewer.grayscale);
            els.toggleGrayscaleBtn.setAttribute('aria-pressed', String(state.viewer.grayscale));
            applyViewerFilters();
        });
        els.toggleInvertBtn.addEventListener('click', () => {
            state.viewer.invert = !state.viewer.invert;
            els.toggleInvertBtn.classList.toggle('active', state.viewer.invert);
            els.toggleInvertBtn.setAttribute('aria-pressed', String(state.viewer.invert));
            applyViewerFilters();
        });
        els.resetViewerBtn.addEventListener('click', resetViewerControls);

        // Analyze action
        els.analyzeBtn.addEventListener('click', runDetection);

        // Export actions
        els.downloadReportBtn.addEventListener('click', downloadTxtReport);
        els.printReportBtn.addEventListener('click', () => window.print());

        // Clear history
        els.clearHistoryBtn.addEventListener('click', () => {
            state.history = [];
            saveHistory();
            renderHistory();
        });

        // Tumor class modal triggers
        document.querySelectorAll('.view-class-btn').forEach((btn) => {
            btn.addEventListener('click', () => {
                const key = btn.getAttribute('data-class-key');
                openClassDetailModal(key);
            });
        });

        // API settings modal
        els.apiSettingsModal.addEventListener('show.bs.modal', () => {
            els.modeDemo.checked = state.settings.mode !== 'live';
            els.modeLive.checked = state.settings.mode === 'live';
            els.apiEndpointInput.value = state.settings.endpoint || DEFAULT_LIVE_ENDPOINT;
            toggleApiUrlField();
            hideApiFeedback();
        });

        els.modeDemo.addEventListener('change', toggleApiUrlField);
        els.modeLive.addEventListener('change', toggleApiUrlField);
        els.testApiBtn.addEventListener('click', testApiConnection);
        els.saveApiSettingsBtn.addEventListener('click', saveApiSettingsFromModal);

        // Support form validation + live backend submission
        els.supportForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            e.stopPropagation();

            els.supportSuccessAlert.classList.add('d-none');
            els.supportSuccessAlert.classList.remove('d-flex');
            els.supportErrorAlert.classList.add('d-none');
            els.supportErrorAlert.classList.remove('d-flex');

            if (!els.supportForm.checkValidity()) {
                els.supportForm.classList.add('was-validated');
                return;
            }

            const payload = {
                name: document.getElementById('supportName').value.trim(),
                email: document.getElementById('supportEmail').value.trim(),
                topic: document.getElementById('supportTopic').value,
                message: document.getElementById('supportMessage').value.trim()
            };

            const submitBtn = els.supportForm.querySelector('button[type="submit"]');
            if (submitBtn) submitBtn.disabled = true;

            try {
                if (state.settings.mode === 'live') {
                    const supportUrl = deriveHealthUrl(state.settings.endpoint).replace('/api/health', '/api/support');
                    const res = await fetch(supportUrl, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    const data = await res.json().catch(() => ({}));
                    if (!res.ok) {
                        throw new Error(data.error || 'Could not submit inquiry.');
                    }
                    els.supportSuccessText.textContent = data.message || 'Thanks! Your inquiry was sent to the server.';
                } else {
                    els.supportSuccessText.textContent = 'Thanks! Your message has been logged in this demo session.';
                }

                els.supportSuccessAlert.classList.remove('d-none');
                els.supportSuccessAlert.classList.add('d-flex');
                els.supportForm.reset();
                els.supportForm.classList.remove('was-validated');

                setTimeout(() => {
                    els.supportSuccessAlert.classList.add('d-none');
                    els.supportSuccessAlert.classList.remove('d-flex');
                }, 6000);
            } catch (err) {
                els.supportErrorText.textContent = err.message || 'Failed to send inquiry.';
                els.supportErrorAlert.classList.remove('d-none');
                els.supportErrorAlert.classList.add('d-flex');
            } finally {
                if (submitBtn) submitBtn.disabled = false;
            }
        });

        // Close mobile navbar collapse after clicking a nav link
        const navCollapse = document.getElementById('navbarContent');
        document.querySelectorAll('#navbarContent .nav-link').forEach((link) => {
            link.addEventListener('click', () => {
                if (navCollapse.classList.contains('show') && window.bootstrap) {
                    bootstrap.Collapse.getInstance(navCollapse)?.hide();
                }
            });
        });
    }

    // ----------------------------------------------------------------------
    // File Handling & Viewer
    // ----------------------------------------------------------------------
    function handleSelectedFile(file) {
        hideUploadAlert();

        if (!ALLOWED_TYPES.includes(file.type)) {
            showUploadAlert('Unsupported file type. Please upload a PNG, JPG/JPEG, or WebP MRI image.');
            return;
        }

        if (file.size > MAX_FILE_SIZE_BYTES) {
            showUploadAlert(`File is too large (${formatBytes(file.size)}). Maximum allowed size is 10 MB.`);
            return;
        }

        const reader = new FileReader();
        reader.onload = (ev) => {
            const dataUrl = ev.target.result;
            state.file = file;
            state.imageDataUrl = dataUrl;
            state.fileName = file.name;
            state.fileSizeBytes = file.size;
            state.isSample = false;
            showLoadedImage(dataUrl);
        };
        reader.onerror = () => {
            showUploadAlert('Could not read the selected image file. Please try another file.');
        };
        reader.readAsDataURL(file);
    }

    function loadSampleScan() {
        hideUploadAlert();
        state.file = null;
        state.imageDataUrl = SAMPLE_MRI_PATH;
        state.fileName = 'sample_brain_mri.jpg';
        state.fileSizeBytes = 21175;
        state.isSample = true;

        // Also attempt to fetch blob for Live Flask API compatibility
        fetch(SAMPLE_MRI_PATH)
            .then((res) => (res.ok ? res.blob() : null))
            .then((blob) => {
                if (blob) {
                    state.file = new File([blob], 'sample_brain_mri.jpg', { type: blob.type || 'image/jpeg' });
                    state.fileSizeBytes = blob.size;
                    updateHudMetadata();
                }
            })
            .catch(() => {
                // Works cleanly even over file:// protocol for preview mode
            });

        showLoadedImage(SAMPLE_MRI_PATH);
    }

    function showLoadedImage(src) {
        resetViewerControls();
        els.mriPreviewImg.onload = () => {
            state.naturalWidth = els.mriPreviewImg.naturalWidth || 224;
            state.naturalHeight = els.mriPreviewImg.naturalHeight || 224;
            updateHudMetadata();
        };
        els.mriPreviewImg.src = src;

        els.dropZone.classList.add('d-none');
        els.viewerWrapper.classList.remove('d-none');
        els.replaceScanBtn.classList.remove('d-none');
        els.analyzeBtn.disabled = false;
        els.readyStatusText.textContent = `Ready to analyze "${state.fileName}"`;
        setResultPanelState('idle');
        els.reportScanId.textContent = 'READY';
    }

    function updateHudMetadata() {
        els.hudFileName.textContent = state.fileName;
        els.hudDimensions.textContent = `${state.naturalWidth}×${state.naturalHeight} · ${formatBytes(state.fileSizeBytes)}`;
    }

    function applyViewerFilters() {
        const { zoom, brightness, contrast, grayscale, invert } = state.viewer;
        const scale = (zoom / 100).toFixed(2);
        const filterParts = [
            `brightness(${brightness}%)`,
            `contrast(${contrast}%)`
        ];
        if (grayscale) filterParts.push('grayscale(100%)');
        if (invert) filterParts.push('invert(100%)');

        els.mriPreviewImg.style.transform = `scale(${scale})`;
        els.mriPreviewImg.style.filter = filterParts.join(' ');

        els.zoomValue.textContent = `${zoom}%`;
        els.hudZoomLabel.textContent = `${zoom}%`;
        els.brightnessValue.textContent = `${brightness}%`;
        els.contrastValue.textContent = `${contrast}%`;
    }

    function resetViewerControls() {
        state.viewer = { zoom: 100, brightness: 100, contrast: 100, grayscale: false, invert: false };
        els.zoomRange.value = 100;
        els.brightnessRange.value = 100;
        els.contrastRange.value = 100;
        els.toggleGrayscaleBtn.classList.remove('active');
        els.toggleGrayscaleBtn.setAttribute('aria-pressed', 'false');
        els.toggleInvertBtn.classList.remove('active');
        els.toggleInvertBtn.setAttribute('aria-pressed', 'false');
        applyViewerFilters();
    }

    function resetWorkspace() {
        state.file = null;
        state.imageDataUrl = null;
        state.fileName = '';
        state.fileSizeBytes = 0;
        state.currentResult = null;
        state.isSample = false;
        els.mriFileInput.value = '';
        els.mriPreviewImg.src = '';
        els.viewerWrapper.classList.add('d-none');
        els.dropZone.classList.remove('d-none');
        els.replaceScanBtn.classList.add('d-none');
        els.analyzeBtn.disabled = true;
        els.readyStatusText.textContent = 'Waiting for an MRI scan to analyze';
        els.reportScanId.textContent = 'IDLE';
        hideUploadAlert();
        setResultPanelState('idle');
    }

    // ----------------------------------------------------------------------
    // Analysis Pipeline (Live Flask API or Demo Preview)
    // ----------------------------------------------------------------------
    async function runDetection() {
        if (!state.imageDataUrl || state.analyzing) return;

        state.analyzing = true;
        hideUploadAlert();
        setAnalyzingUI(true);
        setResultPanelState('loading');

        try {
            let result;
            if (state.settings.mode === 'live') {
                result = await runLiveApiAnalysis();
            } else {
                result = await runDemoPreviewAnalysis();
            }

            state.currentResult = result;
            renderResult(result);
            addHistoryEntry(result);
            setResultPanelState('ready');
        } catch (err) {
            setResultPanelState('idle');
            showUploadAlert(err.message || 'Analysis failed. Check your Flask server connection or switch to Demo Mode.');
        } finally {
            state.analyzing = false;
            setAnalyzingUI(false);
        }
    }

    async function runLiveApiAnalysis() {
        if (!state.file) {
            throw new Error('Cannot post this image to the Flask API without a file object. Please upload a file from your device.');
        }

        const endpoint = state.settings.endpoint || DEFAULT_LIVE_ENDPOINT;
        const [tw, th] = state.modelInputSize;
        await animateStep(1, 'Uploading MRI scan to Flask endpoint…', 150);
        await animateStep(2, `Waiting for backend ${tw}×${th} preprocessing…`, 120);

        const formData = new FormData();
        formData.append('file', state.file, state.fileName);

        let response;
        try {
            response = await fetch(endpoint, { method: 'POST', body: formData });
        } catch {
            throw new Error(`Could not reach Flask server at ${endpoint}. Make sure it is running, or switch to Demo Mode.`);
        }

        const contentType = response.headers.get('content-type') || '';
        if (!response.ok) {
            let errMsg = `Flask server returned HTTP ${response.status}.`;
            if (contentType.includes('application/json')) {
                const errData = await response.json().catch(() => null);
                if (errData?.error) errMsg = errData.error;
            }
            throw new Error(errMsg);
        }

        await animateStep(3, 'Parsing model.keras prediction response…', 120);

        let predictedClass = null;
        let confidencePct = null;
        let probabilities = null;
        let inferenceMs = null;
        let inputSize = state.modelInputSize;

        if (contentType.includes('application/json')) {
            const data = await response.json();
            if (data.error) throw new Error(data.error);
            predictedClass = normalizeClassLabel(data.class || data.prediction || data.label);
            confidencePct = parseConfidence(data.confidence);
            if (data.probabilities && typeof data.probabilities === 'object') {
                probabilities = normalizeProbabilities(data.probabilities);
            }
            if (typeof data.inference_ms === 'number') {
                inferenceMs = data.inference_ms;
            }
            if (Array.isArray(data.input_size) && data.input_size.length === 2) {
                inputSize = data.input_size;
                state.modelInputSize = inputSize;
                updateInputSizeLabels();
            }
        } else {
            throw new Error('Unexpected non-JSON response from Flask backend. Verify the endpoint points to /api/predict.');
        }

        if (!probabilities) {
            probabilities = buildDistributionAroundTop(predictedClass, confidencePct);
        }

        await animateStep(4, 'Compiling clinical report…', 120);

        return {
            id: generateScanId(),
            source: 'live',
            fileName: state.fileName,
            dimensions: `${state.naturalWidth}×${state.naturalHeight}`,
            inputSize,
            inferenceMs,
            timestamp: new Date().toISOString(),
            predictedClass,
            confidence: confidencePct,
            probabilities,
            thumbUrl: state.isSample ? SAMPLE_MRI_PATH : createSmallThumb(els.mriPreviewImg)
        };
    }

    async function runDemoPreviewAnalysis() {
        const [tw, th] = state.modelInputSize;
        await animateStep(1, 'Validating MRI file & color channels…', 420);
        await animateStep(2, `Resizing to ${tw}×${th} & normalizing pixels…`, 480);
        await animateStep(3, 'Simulating 4-class tumor inference…', 620);
        await animateStep(4, 'Compiling screening report…', 380);

        // Deterministic hash from filename & size so re-uploading the same file gives consistent preview output
        const seed = hashString(`${state.fileName}:${state.fileSizeBytes}:${state.naturalWidth}`);
        const lowerName = state.fileName.toLowerCase();

        let topClass;
        if (lowerName.includes('no') || lowerName.includes('normal') || lowerName.includes('healthy')) {
            topClass = 'No Tumor';
        } else if (lowerName.includes('mening')) {
            topClass = 'Meningioma';
        } else if (lowerName.includes('pituit')) {
            topClass = 'Pituitary';
        } else if (lowerName.includes('gliom') || state.isSample) {
            topClass = 'Glioma';
        } else {
            topClass = CLASS_LABELS[seed % CLASS_LABELS.length];
        }

        const confidence = Number((84 + (seed % 140) / 10).toFixed(1)); // 84.0% - 97.9%
        const probabilities = buildDistributionAroundTop(topClass, confidence, seed);

        return {
            id: generateScanId(),
            source: 'demo',
            fileName: state.fileName,
            dimensions: `${state.naturalWidth}×${state.naturalHeight}`,
            timestamp: new Date().toISOString(),
            predictedClass: topClass,
            confidence,
            probabilities,
            thumbUrl: state.isSample ? SAMPLE_MRI_PATH : createSmallThumb(els.mriPreviewImg)
        };
    }

    function animateStep(stepNumber, label, delayMs) {
        els.analysisStepLabel.textContent = label;
        document.querySelectorAll('.step-row').forEach((row) => {
            const num = Number(row.dataset.step);
            const icon = row.querySelector('i');
            row.classList.toggle('is-active', num === stepNumber);
            row.classList.toggle('is-done', num < stepNumber);
            if (icon) {
                if (num < stepNumber) {
                    icon.className = 'bi bi-check-circle-fill';
                } else if (num === stepNumber) {
                    icon.className = 'bi bi-arrow-right-circle-fill';
                } else {
                    icon.className = 'bi bi-circle';
                }
            }
        });
        return new Promise((resolve) => setTimeout(resolve, delayMs));
    }

    function setAnalyzingUI(isBusy) {
        els.analyzeBtn.disabled = isBusy;
        els.analyzeSpinner.classList.toggle('d-none', !isBusy);
        els.analyzeIcon.classList.toggle('d-none', isBusy);
        els.analyzeBtnText.textContent = isBusy ? 'Analyzing…' : 'Run Tumor Detection';
        els.scanLaser.classList.toggle('d-none', !isBusy);
        els.replaceScanBtn.disabled = isBusy;
        els.loadSampleBtn.disabled = isBusy;
    }

    function setResultPanelState(view) {
        els.resultIdleState.classList.toggle('d-none', view !== 'idle');
        els.resultLoadingState.classList.toggle('d-none', view !== 'loading');
        els.resultReadyState.classList.toggle('d-none', view !== 'ready');
    }

    function renderResult(result) {
        const info = CLASS_INFO[result.predictedClass] || CLASS_INFO['No Tumor'];

        els.reportScanId.textContent = result.id;

        // Source notice banner
        const isLive = result.source === 'live';
        els.resultSourceBanner.className = `source-banner ${isLive ? 'source-live' : 'source-demo'} d-flex align-items-center gap-2 mb-3`;
        els.resultSourceBanner.querySelector('i').className = isLive
            ? 'bi bi-check-circle-fill flex-shrink-0'
            : 'bi bi-cone-striped flex-shrink-0';
        els.resultSourceText.textContent = isLive
            ? `Live Flask API — model.keras prediction${typeof result.inferenceMs === 'number' ? ` (${result.inferenceMs} ms)` : ''}.`
            : 'Demo Preview — simulated output (connect Flask backend for real model.keras predictions).';

        // Verdict card
        els.verdictBox.className = `verdict-box verdict-${info.severity} mb-4`;
        els.verdictKicker.textContent = info.badgeText.toUpperCase();
        els.verdictLabel.textContent = info.displayLabel;
        els.verdictTimestamp.textContent = `${result.fileName} · ${formatTimestamp(result.timestamp)}`;
        els.verdictConfidence.textContent = `${result.confidence.toFixed(1)}%`;

        // Sort probabilities descending
        const sortedEntries = CLASS_LABELS
            .map((label) => ({ label, value: result.probabilities[label] ?? 0 }))
            .sort((a, b) => b.value - a.value);

        els.probabilityBars.innerHTML = sortedEntries.map(({ label, value }) => {
            const meta = CLASS_INFO[label];
            const isTop = label === result.predictedClass;
            return `
                <div>
                    <div class="d-flex justify-content-between align-items-center mb-1">
                        <span class="small ${isTop ? 'fw-bold text-dark' : 'text-muted'}">
                            ${label}${isTop ? ' <i class="bi bi-check-circle-fill text-teal ms-1" aria-hidden="true"></i>' : ''}
                        </span>
                        <span class="font-mono small ${isTop ? 'fw-bold text-dark' : 'text-muted'}">${value.toFixed(1)}%</span>
                    </div>
                    <div class="prob-bar-track" role="progressbar" aria-label="${label} probability" aria-valuenow="${value.toFixed(1)}" aria-valuemin="0" aria-valuemax="100">
                        <div class="prob-bar-fill" style="width: 0%; background-color: ${isTop ? meta.barColor : '#94a3b8'};" data-target-width="${Math.max(1, value).toFixed(1)}%"></div>
                    </div>
                </div>
            `;
        }).join('');

        // Trigger smooth width transition
        requestAnimationFrame(() => {
            els.probabilityBars.querySelectorAll('.prob-bar-fill').forEach((bar) => {
                bar.style.width = bar.dataset.targetWidth;
            });
        });

        // Clinical notes
        els.clinicalDescription.textContent = info.description;
        els.clinicalNextStep.textContent = info.nextStep;
    }

    // ----------------------------------------------------------------------
    // Report Download
    // ----------------------------------------------------------------------
    function downloadTxtReport() {
        if (!state.currentResult) return;
        const r = state.currentResult;
        const info = CLASS_INFO[r.predictedClass] || CLASS_INFO['No Tumor'];

        const probLines = CLASS_LABELS
            .map((label) => `  - ${label.padEnd(12, ' ')}: ${(r.probabilities[label] ?? 0).toFixed(2)}%`)
            .join('\n');

        const reportText = [
            '====================================================',
            '       BRAINHEALTH — MRI SCREENING REPORT           ',
            '====================================================',
            `Report ID    : ${r.id}`,
            `Timestamp    : ${new Date(r.timestamp).toLocaleString()}`,
            `Source Mode  : ${r.source === 'live' ? 'Live Flask API (model.keras)' : 'Demo Preview (Simulated Output)'}`,
            `Scan File    : ${r.fileName}`,
            `Dimensions   : ${r.dimensions} px (model input: ${(r.inputSize || state.modelInputSize).join('x')} RGB)`,
            '',
            '----------------------------------------------------',
            'PREDICTION SUMMARY',
            '----------------------------------------------------',
            `Classification : ${info.displayLabel}`,
            `Confidence     : ${r.confidence.toFixed(2)}%`,
            '',
            '4-Class Probability Distribution:',
            probLines,
            '',
            '----------------------------------------------------',
            'CLINICAL GUIDANCE',
            '----------------------------------------------------',
            info.description,
            `Suggested Next Step: ${info.nextStep}`,
            '',
            'DISCLAIMER:',
            'This report is generated for educational and research',
            'purposes only and does not constitute a medical',
            'diagnosis. Always consult a qualified radiologist or',
            'neurologist for clinical evaluation.',
            '===================================================='
        ].join('\n');

        const blob = new Blob([reportText], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `BrainHealth-Report-${r.id}.txt`;
        document.body.appendChild(link);
        link.click();
        link.remove();
        URL.revokeObjectURL(url);
    }

    // ----------------------------------------------------------------------
    // Session Scan History (localStorage)
    // ----------------------------------------------------------------------
    function addHistoryEntry(result) {
        const entry = {
            id: result.id,
            fileName: result.fileName,
            dimensions: result.dimensions,
            timestamp: result.timestamp,
            source: result.source,
            predictedClass: result.predictedClass,
            confidence: result.confidence,
            probabilities: result.probabilities,
            thumbUrl: result.thumbUrl || SAMPLE_MRI_PATH
        };
        state.history = [entry, ...state.history.filter((h) => h.id !== entry.id)].slice(0, 4);
        saveHistory();
        renderHistory();
    }

    function renderHistory() {
        if (!state.history.length) {
            els.historyPanel.classList.add('d-none');
            return;
        }

        els.historyPanel.classList.remove('d-none');
        els.historyCount.textContent = String(state.history.length);

        els.historyList.innerHTML = state.history.map((item) => {
            const info = CLASS_INFO[item.predictedClass] || CLASS_INFO['No Tumor'];
            const badgeCls = info.severity === 'danger' ? 'badge-danger'
                : info.severity === 'warning' ? 'badge-warning' : 'badge-success';

            return `
                <div class="col-md-6 col-xl-3">
                    <button type="button" class="history-item-card d-flex align-items-center gap-3" data-history-id="${escapeHtml(item.id)}">
                        <img src="${escapeHtml(item.thumbUrl)}" alt="" class="history-thumb" aria-hidden="true">
                        <div class="min-w-0 flex-grow-1">
                            <div class="d-flex align-items-center justify-content-between gap-1 mb-1">
                                <span class="class-badge ${badgeCls} x-small py-0 px-2">${escapeHtml(item.predictedClass)}</span>
                                <span class="font-mono x-small fw-semibold text-dark">${Number(item.confidence).toFixed(1)}%</span>
                            </div>
                            <div class="small fw-medium text-truncate text-dark">${escapeHtml(item.fileName)}</div>
                            <div class="x-small text-muted">${item.source === 'live' ? 'Live API' : 'Demo'} · ${formatShortTime(item.timestamp)}</div>
                        </div>
                    </button>
                </div>
            `;
        }).join('');

        els.historyList.querySelectorAll('[data-history-id]').forEach((btn) => {
            btn.addEventListener('click', () => {
                const entry = state.history.find((h) => h.id === btn.dataset.historyId);
                if (!entry) return;
                state.currentResult = entry;
                renderResult(entry);
                setResultPanelState('ready');
                document.getElementById('resultsCard')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
            });
        });
    }

    function loadHistory() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY_HISTORY);
            const parsed = raw ? JSON.parse(raw) : [];
            return Array.isArray(parsed) ? parsed : [];
        } catch {
            return [];
        }
    }

    function saveHistory() {
        try {
            localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(state.history));
        } catch {
            // Storage quota exceeded: drop inline data thumbnails safely
            try {
                const compact = state.history.map((h) => ({ ...h, thumbUrl: SAMPLE_MRI_PATH }));
                localStorage.setItem(STORAGE_KEY_HISTORY, JSON.stringify(compact));
            } catch {
                // Ignore storage errors silently
            }
        }
    }

    // ----------------------------------------------------------------------
    // Tumor Class Modal
    // ----------------------------------------------------------------------
    function openClassDetailModal(classKey) {
        const info = CLASS_INFO[classKey];
        if (!info || !classModalInstance) return;

        const badgeCls = info.severity === 'danger' ? 'badge-danger'
            : info.severity === 'warning' ? 'badge-warning' : 'badge-success';

        els.modalClassBadge.className = `class-badge ${badgeCls} mb-1 d-inline-block`;
        els.modalClassBadge.textContent = info.badgeText;
        els.classDetailModalLabel.textContent = classKey;
        els.modalClassOverview.textContent = info.overview;
        els.modalClassFeatures.innerHTML = info.features.map((f) => `<li class="mb-1">${escapeHtml(f)}</li>`).join('');
        els.modalClassGuidance.textContent = info.nextStep;

        classModalInstance.show();
    }

    // ----------------------------------------------------------------------
    // Backend API Settings Modal
    // ----------------------------------------------------------------------
    function toggleApiUrlField() {
        const isLive = els.modeLive.checked;
        els.apiUrlGroup.classList.toggle('opacity-50', !isLive);
        els.apiEndpointInput.disabled = !isLive;
        els.testApiBtn.disabled = !isLive;
    }

    async function testApiConnection() {
        const url = els.apiEndpointInput.value.trim();
        if (!url) {
            showApiFeedback('warning', 'Please enter a valid Flask endpoint URL first.');
            return;
        }
        const healthUrl = deriveHealthUrl(url);
        showApiFeedback('info', `Checking backend health at ${healthUrl}…`);
        try {
            const res = await fetch(healthUrl, { method: 'GET' });
            const data = await res.json().catch(() => null);
            if (res.ok && data?.model_loaded) {
                const sizeText = Array.isArray(data.input_size) ? data.input_size.join('×') : '128×128';
                showApiFeedback('success', `Connected! Model "${data.model_name}" is loaded (input ${sizeText}).`);
            } else if (res.ok) {
                showApiFeedback('warning', `Server responded HTTP ${res.status}, but model status is unknown.`);
            } else {
                showApiFeedback('danger', data?.error || `Server responded HTTP ${res.status}.`);
            }
        } catch {
            showApiFeedback('danger', 'Unreachable from browser. Ensure Flask is running (python backend/app.py).');
        }
    }

    function saveApiSettingsFromModal() {
        const mode = els.modeLive.checked ? 'live' : 'demo';
        const endpoint = els.apiEndpointInput.value.trim() || DEFAULT_LIVE_ENDPOINT;
        state.settings = { mode, endpoint };
        try {
            localStorage.setItem(STORAGE_KEY_SETTINGS, JSON.stringify(state.settings));
        } catch {
            // Ignore
        }
        syncModeUI();
        apiModalInstance?.hide();
    }

    function syncModeUI() {
        const isLive = state.settings.mode === 'live';
        els.navStatusDot.className = `status-dot ${isLive ? 'status-live' : 'status-demo'}`;
        els.navStatusLabel.textContent = isLive ? 'Live API' : 'Demo Mode';
        els.workspaceModePill.classList.toggle('is-live', isLive);
        els.workspaceModeText.textContent = isLive
            ? 'Live Flask API connected (model.keras)'
            : 'Preview mode active (simulated output)';
    }

    function loadSettings() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY_SETTINGS);
            if (raw) {
                const parsed = JSON.parse(raw);
                return {
                    mode: parsed.mode === 'live' ? 'live' : 'demo',
                    endpoint: parsed.endpoint || DEFAULT_LIVE_ENDPOINT
                };
            }
        } catch {
            // Ignore
        }
        return { mode: 'demo', endpoint: DEFAULT_LIVE_ENDPOINT };
    }

    function showApiFeedback(type, message) {
        els.apiTestFeedback.className = `alert alert-${type} small py-2 px-3 mb-0`;
        els.apiTestFeedback.textContent = message;
    }

    function hideApiFeedback() {
        els.apiTestFeedback.className = 'alert d-none small py-2 px-3 mb-0';
    }

    // ----------------------------------------------------------------------
    // Helpers
    // ----------------------------------------------------------------------
    function showUploadAlert(message) {
        els.uploadAlertText.textContent = message;
        els.uploadAlert.classList.remove('d-none');
        els.uploadAlert.classList.add('d-flex');
    }

    function hideUploadAlert() {
        els.uploadAlert.classList.add('d-none');
        els.uploadAlert.classList.remove('d-flex');
    }

    function normalizeClassLabel(raw) {
        const s = String(raw || '').toLowerCase();
        if (s.includes('gliom')) return 'Glioma';
        if (s.includes('mening')) return 'Meningioma';
        if (s.includes('pituit')) return 'Pituitary';
        return 'No Tumor';
    }

    function parseConfidence(raw) {
        if (typeof raw === 'number') {
            return raw <= 1 ? Number((raw * 100).toFixed(2)) : Number(raw.toFixed(2));
        }
        const cleaned = parseFloat(String(raw || '').replace('%', ''));
        if (Number.isFinite(cleaned)) {
            return cleaned <= 1 ? Number((cleaned * 100).toFixed(2)) : Number(cleaned.toFixed(2));
        }
        return 90.0;
    }

    function normalizeProbabilities(rawObj) {
        const out = {};
        let sum = 0;
        CLASS_LABELS.forEach((label) => {
            const matchKey = Object.keys(rawObj).find((k) => normalizeClassLabel(k) === label);
            const val = matchKey ? Number(rawObj[matchKey]) : 0;
            out[label] = Number.isFinite(val) ? val : 0;
            sum += out[label];
        });
        const scale = sum > 0 && sum <= 1.5 ? 100 : 1;
        CLASS_LABELS.forEach((label) => {
            out[label] = Number((out[label] * scale).toFixed(2));
        });
        return out;
    }

    function buildDistributionAroundTop(topClass, topPct, seed = 42) {
        const clampedTop = Math.min(99.4, Math.max(50, topPct));
        const remainder = Math.max(0.6, 100 - clampedTop);
        const others = CLASS_LABELS.filter((c) => c !== topClass);

        const w1 = 2 + (seed % 5);
        const w2 = 1 + ((seed >> 2) % 4);
        const w3 = 1 + ((seed >> 4) % 3);
        const totalW = w1 + w2 + w3;

        const dist = { [topClass]: Number(clampedTop.toFixed(1)) };
        dist[others[0]] = Number(((remainder * w1) / totalW).toFixed(1));
        dist[others[1]] = Number(((remainder * w2) / totalW).toFixed(1));
        const assigned = dist[topClass] + dist[others[0]] + dist[others[1]];
        dist[others[2]] = Number(Math.max(0.1, 100 - assigned).toFixed(1));
        return dist;
    }

    function createSmallThumb(imgEl) {
        try {
            const canvas = document.createElement('canvas');
            const size = 96;
            canvas.width = size;
            canvas.height = size;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = '#0b1220';
            ctx.fillRect(0, 0, size, size);
            const ratio = Math.min(size / imgEl.naturalWidth, size / imgEl.naturalHeight);
            const w = imgEl.naturalWidth * ratio;
            const h = imgEl.naturalHeight * ratio;
            ctx.drawImage(imgEl, (size - w) / 2, (size - h) / 2, w, h);
            return canvas.toDataURL('image/jpeg', 0.65);
        } catch {
            return SAMPLE_MRI_PATH;
        }
    }

    function generateScanId() {
        const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
        let code = 'BH-';
        for (let i = 0; i < 4; i++) {
            code += chars[Math.floor(Math.random() * chars.length)];
        }
        return code;
    }

    function hashString(str) {
        let h = 2166136261;
        for (let i = 0; i < str.length; i++) {
            h ^= str.charCodeAt(i);
            h = Math.imul(h, 16777619);
        }
        return Math.abs(h);
    }

    function formatBytes(bytes) {
        if (!bytes) return '0 KB';
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }

    function formatTimestamp(iso) {
        const d = new Date(iso);
        return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) + ' · ' + d.toLocaleDateString();
    }

    function formatShortTime(iso) {
        return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }

    function escapeHtml(text) {
        return String(text).replace(/[&<>"']/g, (ch) => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#39;'
        })[ch]);
    }

    // Boot
    document.addEventListener('DOMContentLoaded', init);
})();
