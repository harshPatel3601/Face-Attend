(function () {
    const cfg = window.SURESCAN_CONFIG || {};
    const csrfToken = cfg.csrfToken || '';

    const stepQrEl = document.getElementById('stepIndicatorQr');
    const stepGpsEl = document.getElementById('stepIndicatorGps');
    const stepFaceEl = document.getElementById('stepIndicatorFace');
    const stepDoneEl = document.getElementById('stepIndicatorDone');

    const panelQr = document.getElementById('panelQr');
    const panelGps = document.getElementById('panelGps');
    const panelFace = document.getElementById('panelFace');
    const panelDone = document.getElementById('panelDone');

    const qrVideo = document.getElementById('qrVideo');
    const qrCanvas = document.getElementById('qrCanvas');
    const qrStatus = document.getElementById('qrStatus');
    const manualTokenInput = document.getElementById('manualTokenInput');
    const verifyTokenBtn = document.getElementById('verifyTokenBtn');
    const restartQrBtn = document.getElementById('restartQrBtn');

    const sessionSummary = document.getElementById('sessionSummary');
    const gpsStatus = document.getElementById('gpsStatus');
    const retryGpsBtn = document.getElementById('retryGpsBtn');

    const faceVideo = document.getElementById('faceVideo');
    const faceCanvas = document.getElementById('faceCanvas');
    const faceStatus = document.getElementById('faceStatus');
    const retryFaceBtn = document.getElementById('retryFaceBtn');

    const doneSummary = document.getElementById('doneSummary');

    let activeToken = cfg.initialToken || '';
    let maxAllowedAccuracy = 100;
    let locationProof = '';
    let qrStream = null;
    let faceStream = null;
    let qrScanning = false;
    let qrBusy = false;
    let qrValidating = false;
    let gpsBusy = false;
    let activeWatchId = null;
    let faceScanning = false;
    let faceBusy = false;
    let mismatchAttempts = 0;
    const MAX_MISMATCH_ATTEMPTS = 4;
    let nativeBarcodeDetector = null;
    let nativeDetectorChecked = false;

    function setBox(el, message, kind) {
        if (!el) return;
        el.textContent = message;
        el.className = 'ss-status-box ' + (kind || 'ss-status-info');
    }

    function setStepState(stepEl, state) {
        if (!stepEl) return;
        stepEl.classList.remove('is-active', 'is-done', 'is-failed');
        if (state) stepEl.classList.add(state);
    }

    function stopStream(stream, videoEl) {
        if (stream) {
            stream.getTracks().forEach(t => t.stop());
        }
        if (videoEl) videoEl.srcObject = null;
    }

    function showOnlyPanel(target) {
        [panelQr, panelGps, panelFace, panelDone].forEach(p => {
            if (p) p.classList.add('ss-hidden');
        });
        if (target) target.classList.remove('ss-hidden');
    }

    async function postJson(url, payload) {
        const resp = await fetch(url, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': csrfToken,
                'Accept': 'application/json'
            },
            body: JSON.stringify(payload)
        });
        const text = await resp.text();
        let data = {};
        if (text) {
            try {
                data = JSON.parse(text);
            } catch (e) {
                data = {
                    status: 'error',
                    message: 'Unexpected server response (HTTP ' + resp.status + '). Please refresh and retry.'
                };
            }
        }
        return { ok: resp.ok, status: resp.status, data };
    }

    async function getNativeQrDetector() {
        if (nativeDetectorChecked) {
            return nativeBarcodeDetector;
        }
        nativeDetectorChecked = true;
        if (!('BarcodeDetector' in window)) {
            return null;
        }
        try {
            if (typeof window.BarcodeDetector.getSupportedFormats === 'function') {
                const formats = await window.BarcodeDetector.getSupportedFormats();
                if (!Array.isArray(formats) || !formats.includes('qr_code')) {
                    return null;
                }
            }
            nativeBarcodeDetector = new window.BarcodeDetector({ formats: ['qr_code'] });
        } catch (e) {
            nativeBarcodeDetector = null;
        }
        return nativeBarcodeDetector;
    }

    // ==========================
    // STEP 1: QR SCANNING
    // ==========================
    async function startQrCamera() {
        qrScanning = true;
        setStepState(stepQrEl, 'is-active');
        setBox(qrStatus, 'Point your camera at the professor\'s session QR code...', 'ss-status-info');

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setBox(qrStatus, 'Camera unavailable. Paste the session link or token below.', 'ss-status-warn');
            return;
        }

        try {
            qrStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'environment' }
            });
            qrVideo.srcObject = qrStream;
            setTimeout(scanQrTick, 450);
        } catch (err) {
            setBox(qrStatus, 'Camera permission blocked or unavailable. You can paste the session link/token below.', 'ss-status-warn');
        }
    }

    async function scanQrTick() {
        if (!qrScanning || qrValidating) return;
        if (!qrVideo.videoWidth || qrBusy) {
            setTimeout(scanQrTick, 350);
            return;
        }
        qrBusy = true;

        try {
            const detector = await getNativeQrDetector();
            if (detector) {
                try {
                    const codes = await detector.detect(qrVideo);
                    if (codes && codes.length > 0 && codes[0].rawValue) {
                        qrBusy = false;
                        await validateQrToken(codes[0].rawValue);
                        return;
                    }
                } catch (detErr) {
                    // Disable failing native detector and immediately use OpenCV fallback below
                    nativeBarcodeDetector = null;
                }
            }

            if (!nativeBarcodeDetector) {
                const w = Math.min(720, qrVideo.videoWidth);
                const scale = w / qrVideo.videoWidth;
                qrCanvas.width = w;
                qrCanvas.height = Math.round(qrVideo.videoHeight * scale);
                qrCanvas.getContext('2d').drawImage(qrVideo, 0, 0, qrCanvas.width, qrCanvas.height);
                const imgData = qrCanvas.toDataURL('image/jpeg', 0.8);
                const res = await postJson(cfg.decodeQrUrl, { image: imgData });
                if (res.ok && res.data.status === 'success' && res.data.token) {
                    qrBusy = false;
                    await validateQrToken(res.data.token);
                    return;
                }
            }
        } catch (e) {
            // Keep scanning silently
        }

        qrBusy = false;
        if (qrScanning && !qrValidating) setTimeout(scanQrTick, 550);
    }

    async function validateQrToken(rawToken) {
        if (qrValidating) return;
        const trimmed = (rawToken || '').trim();
        if (!trimmed) {
            setBox(qrStatus, 'Please scan or enter a valid session QR code.', 'ss-status-error');
            return;
        }

        qrValidating = true;
        setBox(qrStatus, 'Validating QR code...', 'ss-status-info');
        let res;
        try {
            res = await postJson(cfg.validateQrUrl, { token: trimmed });
        } catch (err) {
            qrValidating = false;
            setBox(qrStatus, 'Network error validating QR code. Please try again.', 'ss-status-error');
            return;
        }
        qrValidating = false;

        if (!res.ok || res.data.status !== 'success') {
            setStepState(stepQrEl, 'is-failed');
            setBox(qrStatus, res.data.message || 'Invalid or expired QR code.', 'ss-status-error');
            qrScanning = false;
            stopStream(qrStream, qrVideo);
            if (restartQrBtn) restartQrBtn.classList.remove('ss-hidden');
            return;
        }

        activeToken = trimmed;
        maxAllowedAccuracy = Number(res.data.max_gps_accuracy_meters || 100);
        qrScanning = false;
        stopStream(qrStream, qrVideo);
        setStepState(stepQrEl, 'is-done');

        if (sessionSummary) {
            sessionSummary.textContent =
                res.data.subject + ' • ' + res.data.classroom +
                ' (Allowed radius: ' + res.data.allowed_radius_meters +
                'm, Max GPS accuracy: ' + res.data.max_gps_accuracy_meters + 'm)';
        }

        showOnlyPanel(panelGps);
        verifyGpsLocation();
    }

    // ==========================
    // STEP 2: GPS VERIFICATION
    // ==========================
    async function submitLocationReading(pos) {
        const lat = pos.coords.latitude;
        const lon = pos.coords.longitude;
        const acc = pos.coords.accuracy;

        setBox(
            gpsStatus,
            'Checking distance from classroom (GPS accuracy ±' + Math.round(acc) + 'm)...',
            'ss-status-info'
        );

        const res = await postJson(cfg.verifyLocationUrl, {
            token: activeToken,
            latitude: lat,
            longitude: lon,
            accuracy: acc
        });

        if (!res.ok || res.data.status !== 'success') {
            setStepState(stepGpsEl, 'is-failed');
            let msg = res.data.message || 'Location verification failed.';
            if (typeof res.data.distance_meters === 'number') {
                msg += ' (Distance: ' + res.data.distance_meters + 'm, Your GPS: ±' + Math.round(res.data.accuracy_meters) + 'm';
                if (typeof res.data.max_gps_accuracy_meters === 'number') {
                    msg += ', Classroom limit: ±' + res.data.max_gps_accuracy_meters + 'm';
                }
                msg += ')';
                if (
                    typeof res.data.max_gps_accuracy_meters === 'number' &&
                    res.data.accuracy_meters > res.data.max_gps_accuracy_meters
                ) {
                    msg += ' — Move near a window / use phone GPS, or ask your professor to raise Max GPS Accuracy in Classroom Settings.';
                }
            }
            setBox(gpsStatus, msg, 'ss-status-error');
            if (retryGpsBtn) retryGpsBtn.classList.remove('ss-hidden');
            return;
        }

        locationProof = res.data.location_proof;
        setStepState(stepGpsEl, 'is-done');
        setBox(
            gpsStatus,
            res.data.message + ' Distance: ' + res.data.distance_meters + 'm (Accuracy ±' + Math.round(res.data.accuracy_meters) + 'm).',
            'ss-status-ok'
        );

        setTimeout(function () {
            showOnlyPanel(panelFace);
            startFaceVerification();
        }, 700);
    }

    function verifyGpsLocation() {
        if (gpsBusy) return;
        gpsBusy = true;
        setStepState(stepGpsEl, 'is-active');
        if (retryGpsBtn) retryGpsBtn.classList.add('ss-hidden');

        if (!navigator.geolocation) {
            gpsBusy = false;
            setStepState(stepGpsEl, 'is-failed');
            setBox(gpsStatus, 'Geolocation is not supported by your browser.', 'ss-status-error');
            return;
        }

        setBox(gpsStatus, 'Requesting GPS location permission and locking coordinates...', 'ss-status-info');

        let bestPos = null;
        let settled = false;
        let watchId = null;
        let timerId = null;

        function clearGeoWatch() {
            if (watchId !== null) {
                navigator.geolocation.clearWatch(watchId);
                watchId = null;
            }
            activeWatchId = null;
            if (timerId !== null) {
                clearTimeout(timerId);
                timerId = null;
            }
        }

        function finalize(pos) {
            if (settled) return;
            settled = true;
            clearGeoWatch();
            submitLocationReading(pos)
                .catch(function () {
                    setStepState(stepGpsEl, 'is-failed');
                    setBox(gpsStatus, 'Network error verifying location. Please retry.', 'ss-status-error');
                    if (retryGpsBtn) retryGpsBtn.classList.remove('ss-hidden');
                })
                .finally(function () {
                    gpsBusy = false;
                });
        }

        function handleGeoError(err) {
            if (settled) return;
            if (bestPos) {
                finalize(bestPos);
                return;
            }
            settled = true;
            clearGeoWatch();
            gpsBusy = false;
            setStepState(stepGpsEl, 'is-failed');
            if (err && err.code === 1) {
                setBox(gpsStatus, 'Location permission denied. Please allow browser location access and retry.', 'ss-status-error');
            } else {
                setBox(gpsStatus, 'Unable to read GPS location (' + (err ? err.message : 'timeout') + '). Move near a window or turn on high-accuracy GPS.', 'ss-status-error');
            }
            if (retryGpsBtn) retryGpsBtn.classList.remove('ss-hidden');
        }

        watchId = navigator.geolocation.watchPosition(
            function (pos) {
                if (!bestPos || pos.coords.accuracy < bestPos.coords.accuracy) {
                    bestPos = pos;
                }
                if (pos.coords.accuracy <= maxAllowedAccuracy) {
                    finalize(bestPos);
                    return;
                }
                setBox(
                    gpsStatus,
                    'Refining GPS accuracy (currently ±' + Math.round(bestPos.coords.accuracy) + 'm, classroom limit ±' + maxAllowedAccuracy + 'm)...',
                    'ss-status-info'
                );
                if (timerId === null) {
                    timerId = setTimeout(function () {
                        if (bestPos) finalize(bestPos);
                    }, 3500);
                }
            },
            handleGeoError,
            { enableHighAccuracy: true, timeout: 15000, maximumAge: 0 }
        );
        activeWatchId = watchId;
    }

    // ==========================
    // STEP 3: LIVE FACE VERIFICATION
    // ==========================
    async function startFaceVerification() {
        faceScanning = true;
        mismatchAttempts = 0;
        setStepState(stepFaceEl, 'is-active');
        if (retryFaceBtn) retryFaceBtn.classList.add('ss-hidden');
        setBox(faceStatus, 'Opening front camera for live face verification...', 'ss-status-info');

        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            setStepState(stepFaceEl, 'is-failed');
            setBox(faceStatus, 'Camera access is not supported by this browser.', 'ss-status-error');
            return;
        }

        try {
            faceStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user' }
            });
            faceVideo.srcObject = faceStream;
            setBox(faceStatus, 'Look directly at the camera...', 'ss-status-info');
            setTimeout(captureAndVerifyFace, 900);
        } catch (err) {
            setStepState(stepFaceEl, 'is-failed');
            setBox(faceStatus, 'Camera permission denied. Please allow camera access and retry.', 'ss-status-error');
            if (retryFaceBtn) retryFaceBtn.classList.remove('ss-hidden');
        }
    }

    async function captureAndVerifyFace() {
        if (!faceScanning) return;
        if (!faceVideo.videoWidth || faceBusy) {
            setTimeout(captureAndVerifyFace, 300);
            return;
        }
        faceBusy = true;

        try {
            const targetW = 320;
            const scale = targetW / faceVideo.videoWidth;
            faceCanvas.width = targetW;
            faceCanvas.height = Math.round(faceVideo.videoHeight * scale);
            faceCanvas.getContext('2d').drawImage(faceVideo, 0, 0, faceCanvas.width, faceCanvas.height);
            const imageData = faceCanvas.toDataURL('image/jpeg', 0.65);

            const res = await postJson(cfg.verifyFaceUrl, {
                token: activeToken,
                location_proof: locationProof,
                image: imageData
            });

            if (res.ok && res.data.status === 'success') {
                faceScanning = false;
                stopStream(faceStream, faceVideo);
                setStepState(stepFaceEl, 'is-done');
                setStepState(stepDoneEl, 'is-done');
                setBox(faceStatus, res.data.message, 'ss-status-ok');

                if (doneSummary) {
                    doneSummary.textContent =
                        res.data.subject + ' at ' + res.data.classroom +
                        ' • Distance: ' + res.data.distance_meters + 'm' +
                        ' • Time: ' + res.data.time;
                }
                showOnlyPanel(panelDone);
                faceBusy = false;
                return;
            }

            if (res.data.status === 'analyzing') {
                setBox(faceStatus, res.data.message || 'Analyzing face...', 'ss-status-warn');
            } else if (res.data.message === 'Face verification failed.' && mismatchAttempts < MAX_MISMATCH_ATTEMPTS - 1) {
                mismatchAttempts += 1;
                setBox(
                    faceStatus,
                    'Adjusting face match (attempt ' + (mismatchAttempts + 1) + '/' + MAX_MISMATCH_ATTEMPTS + ')... Hold steady in clear lighting.',
                    'ss-status-warn'
                );
            } else {
                faceScanning = false;
                stopStream(faceStream, faceVideo);
                setStepState(stepFaceEl, 'is-failed');
                setBox(faceStatus, res.data.message || 'Face verification failed.', 'ss-status-error');
                if (retryFaceBtn) retryFaceBtn.classList.remove('ss-hidden');
                faceBusy = false;
                return;
            }
        } catch (err) {
            setBox(faceStatus, 'Network error verifying face. Retrying...', 'ss-status-warn');
        }

        faceBusy = false;
        if (faceScanning) setTimeout(captureAndVerifyFace, 600);
    }

    // Event wiring
    if (verifyTokenBtn && manualTokenInput) {
        verifyTokenBtn.addEventListener('click', function () {
            validateQrToken(manualTokenInput.value);
        });
    }
    if (restartQrBtn) {
        restartQrBtn.addEventListener('click', function () {
            restartQrBtn.classList.add('ss-hidden');
            startQrCamera();
        });
    }
    if (retryGpsBtn) {
        retryGpsBtn.addEventListener('click', verifyGpsLocation);
    }
    if (retryFaceBtn) {
        retryFaceBtn.addEventListener('click', startFaceVerification);
    }

    window.addEventListener('pagehide', function () {
        qrScanning = false;
        faceScanning = false;
        stopStream(qrStream, qrVideo);
        stopStream(faceStream, faceVideo);
        if (activeWatchId !== null && navigator.geolocation) {
            navigator.geolocation.clearWatch(activeWatchId);
            activeWatchId = null;
        }
    });

    // Initialize workflow
    if (activeToken) {
        if (manualTokenInput) manualTokenInput.value = activeToken;
        validateQrToken(activeToken);
    } else {
        startQrCamera();
    }
})();
