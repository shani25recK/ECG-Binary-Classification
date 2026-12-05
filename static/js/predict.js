// ECG upload, preview and prediction. All text is inserted with textContent (no HTML injection).
(function () {
  const root = document.getElementById('predict-app');
  if (!root) return;

  const MAX_BYTES = Number(root.dataset.maxMb) * 1024 * 1024;
  const MODEL_READY = root.dataset.ready === 'true';
  const URL = root.dataset.url;
  const ALLOWED_TYPES = ['image/jpeg', 'image/png'];
  const ALLOWED_EXT = ['jpg', 'jpeg', 'png'];

  const $ = (id) => document.getElementById(id);
  const input = $('fileInput'), dropzone = $('dropzone'), previewWrap = $('previewWrap');
  const previewImg = $('previewImg'), fileName = $('fileName'), fileSize = $('fileSize');
  const btnPredict = $('btnPredict'), btnRemove = $('btnRemove'), btnReplace = $('btnReplace');
  const alertBox = $('alertBox'), spinner = $('spinner'), btnLabel = $('btnLabel');
  const resultPanel = $('resultPanel'), emptyPanel = $('emptyPanel');

  let currentFile = null;
  let previewUrl = null;

  function showError(message) {
    alertBox.textContent = message;
    alertBox.classList.remove('d-none');
  }
  function clearError() { alertBox.classList.add('d-none'); alertBox.textContent = ''; }
  function formatSize(bytes) { return bytes > 1048576 ? (bytes / 1048576).toFixed(2) + ' MB' : (bytes / 1024).toFixed(1) + ' KB'; }

  function hideResult() { resultPanel.classList.add('d-none'); emptyPanel.classList.remove('d-none'); }

  function updateButtons() {
    btnPredict.disabled = !currentFile || !MODEL_READY;
  }

  function setFile(file) {
    clearError();
    if (!file) return;
    const ext = (file.name.split('.').pop() || '').toLowerCase();
    if (!ALLOWED_EXT.includes(ext) || (file.type && !ALLOWED_TYPES.includes(file.type))) {
      showError('Unsupported file type. Please choose a JPG, JPEG or PNG image.');
      return;
    }
    if (file.size === 0) { showError('The selected file is empty.'); return; }
    if (file.size > MAX_BYTES) { showError('The file is too large. Maximum size is ' + root.dataset.maxMb + ' MB.'); return; }

    currentFile = file;
    if (previewUrl) window.URL.revokeObjectURL(previewUrl);
    previewUrl = window.URL.createObjectURL(file);
    previewImg.src = previewUrl;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    dropzone.classList.add('d-none');
    previewWrap.classList.remove('d-none');
    hideResult();
    updateButtons();
  }

  function reset() {
    currentFile = null;
    input.value = '';
    if (previewUrl) { window.URL.revokeObjectURL(previewUrl); previewUrl = null; }
    previewImg.removeAttribute('src');
    previewWrap.classList.add('d-none');
    dropzone.classList.remove('d-none');
    clearError();
    hideResult();
    updateButtons();
  }

  function openPicker() { input.value = ''; input.click(); }

  // --- file selection --------------------------------------------------------------------
  dropzone.addEventListener('click', openPicker);
  dropzone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openPicker(); } });
  input.addEventListener('change', () => setFile(input.files[0]));
  btnReplace.addEventListener('click', openPicker);
  btnRemove.addEventListener('click', reset);

  ['dragenter', 'dragover'].forEach((evt) => dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); }));
  ['dragleave', 'drop'].forEach((evt) => dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); }));
  dropzone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (!files || !files.length) return;
    setFile(files[0]);
    if (files.length > 1) showError('Only one image can be classified at a time; the first file was used.');
  });
  // Prevent the browser from opening a file dropped outside the drop zone
  ['dragover', 'drop'].forEach((evt) => window.addEventListener(evt, (e) => { if (!dropzone.contains(e.target)) e.preventDefault(); }));

  // --- prediction ------------------------------------------------------------------------
  function renderResult(r) {
    const badge = $('resultBadge');
    badge.className = 'result-badge ' + (r.is_positive_class ? 'positive' : 'negative');
    $('resultIcon').className = 'bi ' + (r.is_positive_class ? 'bi-exclamation-triangle-fill' : 'bi-check-circle-fill');
    $('resultClass').textContent = r.predicted_class.toUpperCase();
    $('resultConfidence').textContent = r.confidence.toFixed(2) + '%';
    $('resultMeta').textContent = 'Positive class: ' + r.positive_class + ' | decision threshold: ' + r.threshold;

    const list = $('probList');
    list.textContent = '';
    r.probabilities.forEach((p) => {
      const row = document.createElement('div'); row.className = 'prob-row';
      const head = document.createElement('div'); head.className = 'prob-head';
      const name = document.createElement('span'); name.textContent = p.class + ' probability';
      const value = document.createElement('span'); value.textContent = p.probability.toFixed(2) + '%';
      head.append(name, value);
      const track = document.createElement('div'); track.className = 'prob-track';
      const fill = document.createElement('div');
      fill.className = 'prob-fill ' + (p.class === r.positive_class ? 'positive' : 'negative');
      track.appendChild(fill);
      row.append(head, track);
      list.appendChild(row);
      requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = p.probability + '%'; }));
    });

    emptyPanel.classList.add('d-none');
    resultPanel.classList.remove('d-none');
  }

  btnPredict.addEventListener('click', async () => {
    if (!currentFile || !MODEL_READY) return;
    clearError();
    btnPredict.disabled = true;
    spinner.classList.remove('d-none');
    btnLabel.textContent = 'Analysing...';

    const form = new FormData();
    form.append('ecg_image', currentFile);
    try {
      const response = await fetch(URL, { method: 'POST', body: form, headers: { Accept: 'application/json' } });
      let data = null;
      try { data = await response.json(); } catch (_) { /* non-JSON error page */ }
      if (!response.ok || !data || !data.success) {
        showError((data && data.error) || 'The server returned an unexpected response (HTTP ' + response.status + ').');
      } else {
        renderResult(data.result);
      }
    } catch (err) {
      showError('Could not reach the server. Is the Flask application still running?');
    } finally {
      spinner.classList.add('d-none');
      btnLabel.textContent = 'Predict';
      updateButtons();
    }
  });

  updateButtons();
})();
