const byId = id => document.getElementById(id);
const form = byId('analysis-form');
const controls = byId('controls');
const input = byId('images');
const dropzone = byId('dropzone');
const queue = byId('queue');
const run = byId('run');
const task = byId('task');
const mode = byId('mode');
const compareToggle = byId('compare-toggle');
const compareField = byId('compare-field');
const compareResults = byId('compare-results');
const modelLabels = byId('model-labels');
const batchSummary = byId('batch-summary');
const batchSummaryText = byId('batch-summary-text');
const exportJsonBtn = byId('export-json');
const exportCsvBtn = byId('export-csv');
const cameraOpenBtn = byId('camera-open');
const cameraPanel = byId('camera-panel');
const cameraStreamEl = byId('camera-stream');
const cameraCaptureBtn = byId('camera-capture');
const cameraCloseBtn = byId('camera-close');
const uploadError = byId('upload-error');
const analysisError = byId('analysis-error');
const status = byId('status');
const preview = byId('preview');
const originalView = byId('original-view');
const resultView = byId('result-view');

const MAX_IMAGES = 8;
const MAX_BYTES = 8 * 1024 * 1024;
const acceptedTypes = new Map([
  ['jpg', 'image/jpeg'],
  ['jpeg', 'image/jpeg'],
  ['png', 'image/png'],
  ['webp', 'image/webp'],
  ['bmp', 'image/bmp'],
]);
const allowedTypes = new Set(acceptedTypes.values());
const taskDescriptions = {
  detect: 'Locate animals with bounding boxes.',
  classify: 'Rank likely labels for each image.',
  segment: 'Trace the outlines of individual animals.',
};

let entries = [];
let activeIndex = 0;
let showingOriginal = false;
let running = false;
let batchTiming = null;
let comparisonResult = null;
let modelCatalog = [];
let cameraStream = null;
let accuracyUnavailable = false;
let preferredMode = mode.value;

function message(element, value) {
  element.textContent = value;
  element.hidden = !value;
}

function button(label, className) {
  const element = document.createElement('button');
  element.type = 'button';
  element.textContent = label;
  element.className = className;
  return element;
}

function selectEntry(index) {
  activeIndex = index;
  showingOriginal = false;
  queue.querySelectorAll('.queue-select').forEach((item, position) => {
    item.setAttribute('aria-pressed', String(position === index));
  });
  renderInspector();
}

function renderQueue() {
  byId('queue-count').textContent = entries.length + ' / ' + MAX_IMAGES;
  queue.hidden = entries.length === 0;
  queue.replaceChildren();
  entries.forEach(({ file, url }, index) => {
    const row = document.createElement('li');
    const select = button('', 'queue-select');
    select.setAttribute('aria-pressed', String(index === activeIndex));
    select.title = file.name;
    select.addEventListener('click', () => selectEntry(index));

    const thumbnail = document.createElement('img');
    thumbnail.alt = '';
    thumbnail.src = url;
    const name = document.createElement('span');
    name.textContent = file.name;
    select.append(thumbnail, name);

    const remove = button('×', 'queue-remove');
    remove.setAttribute('aria-label', 'Remove ' + file.name);
    remove.addEventListener('click', () => {
      URL.revokeObjectURL(url);
      entries.splice(index, 1);
      if (activeIndex > index) activeIndex -= 1;
      activeIndex = Math.max(0, Math.min(activeIndex, entries.length - 1));
      message(uploadError, '');
      invalidateResults();
      const next = queue.querySelectorAll('.queue-remove')[Math.min(index, entries.length - 1)];
      (next || input).focus();
    });

    row.append(select, remove);
    queue.append(row);
  });
}

function addFiles(files) {
  if (running) return;
  const errors = [];
  const firstAdded = entries.length;

  for (const upload of files) {
    if (entries.length === MAX_IMAGES) {
      errors.push('The queue is full. Remove an image to make room.');
      break;
    }
    const extension = upload.name.split('.').pop().toLowerCase();
    const type = upload.type === 'image/x-ms-bmp' ? 'image/bmp' : upload.type || acceptedTypes.get(extension);
    if (!allowedTypes.has(type)) {
      errors.push(upload.name + ' must be a JPG, PNG, WEBP or BMP image.');
      continue;
    }
    if (upload.size === 0 || upload.size > MAX_BYTES) {
      errors.push(upload.name + ' must be between 1 byte and 8 MiB.');
      continue;
    }
    const file = type === upload.type ? upload : new File([upload], upload.name, { type });
    entries.push({ file, url: URL.createObjectURL(file), prediction: null });
  }

  message(uploadError, errors.join(' '));
  if (entries.length > firstAdded) {
    activeIndex = firstAdded;
    invalidateResults();
  }
}

function invalidateResults() {
  entries.forEach(entry => { entry.prediction = null; });
  batchTiming = null;
  comparisonResult = null;
  showingOriginal = false;
  message(analysisError, '');
  renderQueue();
  renderInspector();
}

function updateSettings() {
  const isClassification = task.value === 'classify';
  const isSegmentation = task.value === 'segment';
  const onlySpeed = isClassification && accuracyUnavailable;
  if (isSegmentation) compareToggle.checked = false;
  compareField.hidden = isSegmentation;
  const comparing = compareToggle.checked && !isSegmentation;

  byId('task-hint').textContent = taskDescriptions[task.value];
  byId('mode-field').hidden = isSegmentation || comparing;
  mode.disabled = isSegmentation || comparing;
  mode.options[0].disabled = onlySpeed;
  mode.value = onlySpeed ? 'speed' : preferredMode;
  message(byId('mode-hint'), onlySpeed ? 'Speed is available. The Accuracy checkpoint is missing on this server.' : '');
  byId('thresholds').hidden = isClassification;
  updateModelLabelsHint();
}

function updateModelLabelsHint() {
  if (!modelCatalog.length) {
    message(modelLabels, '');
    return;
  }
  const effectiveMode = task.value === 'segment' ? 'accuracy' : mode.value;
  const match = modelCatalog.find(item => item.task === task.value && item.mode === effectiveMode);
  if (!match || !match.labels?.length || compareToggle.checked) {
    message(modelLabels, '');
    return;
  }
  message(modelLabels, 'Supported labels (' + match.name + '): ' + match.labels.join(', '));
}

function renderBatchSummary() {
  const analyzed = entries.filter(entry => entry.prediction);
  if (!analyzed.length || comparisonResult) {
    batchSummary.hidden = true;
    return;
  }
  const counts = new Map();
  let totalItems = 0;
  const sampleTask = analyzed[0].prediction.task;
  for (const { prediction } of analyzed) {
    if (prediction.task === 'classify') {
      counts.set(prediction.top_label, (counts.get(prediction.top_label) || 0) + 1);
      totalItems += 1;
    } else {
      const items = prediction.detections ?? prediction.masks ?? [];
      totalItems += items.length;
      for (const item of items) {
        counts.set(item.label, (counts.get(item.label) || 0) + 1);
      }
    }
  }
  const breakdown = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([label, count]) => count + ' ' + label)
    .join(', ');
  const noun = sampleTask === 'classify' ? 'top labels' : (sampleTask === 'detect' ? 'detections' : 'outlines');
  const imageText = analyzed.length === 1 ? '1 image' : analyzed.length + ' images';
  batchSummaryText.textContent = 'Batch summary · ' + imageText + ' · ' + totalItems + ' ' + noun +
    (breakdown ? ' (' + breakdown + ')' : '');
  batchSummary.hidden = false;
}

function renderCompareResults() {
  compareResults.replaceChildren();
  if (!comparisonResult) {
    compareResults.hidden = true;
    return;
  }
  const cards = [
    { heading: 'Speed mode', pred: comparisonResult.speed, reason: null },
    { heading: 'Accuracy mode', pred: comparisonResult.accuracy, reason: comparisonResult.accuracy_unavailable_reason },
  ];
  for (const { heading, pred, reason } of cards) {
    const card = document.createElement('article');
    card.className = 'compare-card';
    const header = document.createElement('header');
    const title = document.createElement('h3');
    title.textContent = heading;
    const meta = document.createElement('span');
    meta.className = 'compare-meta';
    meta.textContent = pred ? pred.model_used + ' · ' + pred.inference_ms + ' ms' : 'Unavailable';
    header.append(title, meta);
    card.append(header);

    if (!pred) {
      const note = document.createElement('p');
      note.className = 'hint';
      note.textContent = reason || 'Model unavailable.';
      card.append(note);
    } else {
      const img = document.createElement('img');
      img.src = 'data:image/png;base64,' + pred.annotated_image_b64;
      img.alt = heading + ' result for ' + comparisonResult.filename;
      card.append(img);

      const list = document.createElement('ul');
      list.className = 'compare-list';
      const items = (pred.detections ?? pred.masks ?? pred.all_classes ?? []).slice(0, 5);
      if (!items.length) {
        const li = document.createElement('li');
        li.textContent = 'No animals detected at current threshold.';
        list.append(li);
      } else {
        for (const item of items) {
          const li = document.createElement('li');
          const lbl = document.createElement('strong');
          lbl.textContent = item.label;
          const conf = document.createElement('span');
          conf.textContent = (item.confidence * 100).toFixed(1) + '%';
          li.append(lbl, conf);
          list.append(li);
        }
      }
      card.append(list);
    }
    compareResults.append(card);
  }
  compareResults.hidden = false;
}

function renderInspector() {
  const entry = entries[activeIndex];
  const prediction = entry?.prediction;
  const classified = prediction?.task === 'classify';
  const hasOverlay = Boolean(prediction && (!classified || prediction.gradcam_applied));

  preview.hidden = !entry;
  byId('empty').hidden = !!entry;
  byId('view').hidden = !hasOverlay || Boolean(comparisonResult);
  byId('predictions').hidden = !prediction || Boolean(comparisonResult);
  run.disabled = running || !entries.length;
  run.textContent = running
    ? 'Analyzing…'
    : (compareToggle.checked && task.value !== 'segment' ? 'Compare modes' : 'Run analysis');

  renderBatchSummary();
  renderCompareResults();

  if (entry) {
    const annotated = hasOverlay && !showingOriginal && !comparisonResult;
    preview.src = annotated ? 'data:image/png;base64,' + prediction.annotated_image_b64 : entry.url;
    preview.alt = (annotated ? 'Analysis result for ' : 'Preview of ') + entry.file.name;
  } else {
    preview.removeAttribute('src');
    preview.alt = '';
  }

  if (running) {
    status.textContent = compareToggle.checked
      ? 'Comparing Speed vs. Accuracy on ' + entry.file.name + '…'
      : (entries.length === 1 ? 'Analyzing one image…' : 'Analyzing ' + entries.length + ' images…');
    return;
  }
  if (comparisonResult) {
    const speedMs = comparisonResult.speed.inference_ms;
    const accMs = comparisonResult.accuracy ? comparisonResult.accuracy.inference_ms + ' ms' : 'unavailable';
    status.textContent = comparisonResult.filename + ' · Speed: ' + speedMs + ' ms vs. Accuracy: ' + accMs;
    return;
  }
  if (!prediction) {
    status.textContent = entry
      ? entry.file.name + ' · Ready to analyze'
      : 'Analysis results will appear below the preview.';
    return;
  }

  resultView.textContent = prediction.gradcam_applied ? 'Grad-CAM' : 'Result';
  originalView.setAttribute('aria-pressed', String(showingOriginal));
  resultView.setAttribute('aria-pressed', String(!showingOriginal));
  status.textContent = entry.file.name + ' · Model time ' + batchTiming + ' ms for ' +
    (entries.length === 1 ? '1 image' : entries.length + ' images');
  byId('model').textContent = prediction.model_used;

  const download = byId('download');
  download.hidden = !hasOverlay;
  if (hasOverlay) {
    download.href = 'data:image/png;base64,' + prediction.annotated_image_b64;
    const suffix = prediction.gradcam_applied ? '-gradcam.png' : '-visionai.png';
    download.download = entry.file.name.replace(/\.[^.]+$/, '') + suffix;
    download.textContent = prediction.gradcam_applied ? 'Download Grad-CAM overlay' : 'Download result image';
  }
  renderPredictions(prediction);
}

function renderPredictions(prediction) {
  const list = byId('prediction-list');
  const labels = prediction.detections ?? prediction.masks ?? prediction.all_classes;
  const title = byId('prediction-title');
  title.textContent = {
    classify: 'Ranked labels',
    detect: 'Detections',
    segment: 'Animal outlines',
  }[prediction.task];

  list.replaceChildren();
  if (!labels.length) {
    const row = document.createElement('li');
    row.textContent = 'No animals found at the current confidence threshold.';
    list.append(row);
    return;
  }

  for (const item of labels) {
    const row = document.createElement('li');
    const label = document.createElement('strong');
    label.textContent = item.label;
    const confidence = document.createElement('span');
    confidence.textContent = (item.confidence * 100).toFixed(1) + '% confidence';
    row.append(label, confidence);
    if (item.points || item.x1 !== undefined) {
      const detail = document.createElement('span');
      detail.textContent = item.points
        ? item.points.length + ' outline points'
        : 'Box: (' + Math.round(item.x1) + ', ' + Math.round(item.y1) +
          ') to (' + Math.round(item.x2) + ', ' + Math.round(item.y2) + ')';
      row.append(detail);
    }
    list.append(row);
  }
}

async function responseError(response) {
  const payload = await response.json().catch(() => null);
  const detail = payload?.detail ?? payload?.error;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map(issue => issue.msg).join(' ');
  return response.status === 429
    ? 'Too many requests. Wait a moment and try again.'
    : 'Analysis failed (HTTP ' + response.status + ').';
}

input.addEventListener('change', () => {
  addFiles(input.files);
  input.value = '';
});
dropzone.addEventListener('dragover', event => {
  event.preventDefault();
  if (!running) dropzone.classList.add('drag');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', event => {
  event.preventDefault();
  dropzone.classList.remove('drag');
  addFiles(event.dataTransfer.files);
});

form.addEventListener('change', event => {
  if (!event.target.name) return;
  if (event.target === mode) preferredMode = mode.value;
  updateSettings();
  invalidateResults();
});
for (const name of ['confidence', 'iou']) {
  byId(name).addEventListener('input', event => {
    byId(name + '-value').textContent = Number(event.target.value).toFixed(2);
  });
}
originalView.addEventListener('click', () => { showingOriginal = true; renderInspector(); });
resultView.addEventListener('click', () => { showingOriginal = false; renderInspector(); });

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (!entries.length || running) return;

  const comparing = compareToggle.checked && task.value !== 'segment';
  const data = new FormData(form);
  data.delete('compare');
  if (comparing) {
    data.delete('mode');
    data.append('file', entries[activeIndex].file);
  } else {
    for (const { file } of entries) data.append('files', file);
  }
  running = true;
  controls.disabled = true;
  invalidateResults();

  try {
    const endpoint = comparing ? '/api/v1/compare' : '/api/v1/predict/batch';
    const response = await fetch(endpoint, { method: 'POST', body: data });
    if (!response.ok) {
      message(analysisError, await responseError(response));
      return;
    }
    const payload = await response.json();
    if (comparing) {
      comparisonResult = payload;
      return;
    }
    if (payload.results?.length !== entries.length) {
      message(analysisError, 'Analysis returned an incomplete batch. Run it again.');
      return;
    }
    batchTiming = payload.inference_ms;
    payload.results.forEach((result, index) => {
      entries[index].prediction = result.prediction;
    });
  } catch {
    message(analysisError, 'Could not read the analysis response. Check the server and try again.');
  } finally {
    running = false;
    controls.disabled = false;
    renderInspector();
    if (document.activeElement === document.body) run.focus();
  }
});

function triggerDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

exportJsonBtn.addEventListener('click', () => {
  const rows = entries
    .filter(entry => entry.prediction)
    .map(({ file, prediction }) => {
      const { annotated_image_b64, ...rest } = prediction;
      return { filename: file.name, ...rest };
    });
  if (!rows.length) return;
  triggerDownload('visionai-batch-results.json', JSON.stringify({ batch_inference_ms: batchTiming, results: rows }, null, 2), 'application/json');
});

exportCsvBtn.addEventListener('click', () => {
  const header = ['filename', 'task', 'model_used', 'inference_ms', 'label', 'confidence', 'x1', 'y1', 'x2', 'y2'];
  const lines = [header.join(',')];
  const esc = value => '"' + String(value ?? '').replace(/"/g, '""') + '"';
  for (const { file, prediction } of entries) {
    if (!prediction) continue;
    const items = prediction.detections ?? prediction.masks ?? prediction.all_classes ?? [];
    if (!items.length) {
      lines.push([file.name, prediction.task, prediction.model_used, prediction.inference_ms, '', '', '', '', '', ''].map(esc).join(','));
      continue;
    }
    for (const item of items) {
      lines.push([
        file.name, prediction.task, prediction.model_used, prediction.inference_ms,
        item.label, item.confidence, item.x1 ?? '', item.y1 ?? '', item.x2 ?? '', item.y2 ?? '',
      ].map(esc).join(','));
    }
  }
  triggerDownload('visionai-batch-results.csv', lines.join('\n'), 'text/csv;charset=utf-8');
});

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }
  cameraStreamEl.srcObject = null;
  cameraPanel.hidden = true;
}

cameraOpenBtn.addEventListener('click', async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    message(uploadError, 'Camera capture is not supported in this browser.');
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    cameraStreamEl.srcObject = cameraStream;
    cameraPanel.hidden = false;
    message(uploadError, '');
  } catch {
    message(uploadError, 'Could not access the camera. Check browser permissions.');
  }
});

cameraCloseBtn.addEventListener('click', stopCamera);

cameraCaptureBtn.addEventListener('click', () => {
  if (!cameraStream || !cameraStreamEl.videoWidth) return;
  const canvas = document.createElement('canvas');
  canvas.width = cameraStreamEl.videoWidth;
  canvas.height = cameraStreamEl.videoHeight;
  canvas.getContext('2d').drawImage(cameraStreamEl, 0, 0);
  canvas.toBlob(blob => {
    if (!blob) return;
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    const file = new File([blob], 'camera-' + stamp + '.jpg', { type: 'image/jpeg' });
    addFiles([file]);
    stopCamera();
  }, 'image/jpeg', 0.92);
});

updateSettings();

fetch('/health').then(async response => {
  if (!response.ok) return;
  const health = await response.json();
  accuracyUnavailable = health.models_unavailable?.includes('cls_accuracy') ?? false;
  updateSettings();
}).catch(() => {
  // The inference request reports any server error when the user runs a batch.
});

fetch('/api/v1/models').then(async response => {
  if (!response.ok) return;
  const payload = await response.json();
  modelCatalog = payload.models ?? [];
  updateModelLabelsHint();
}).catch(() => {
  // Labels hint is optional; core inference works without it.
});
