const byId = id => document.getElementById(id);
const form = byId('analysis-form');
const controls = byId('controls');
const input = byId('images');
const dropzone = byId('dropzone');
const queue = byId('queue');
const run = byId('run');
const task = byId('task');
const mode = byId('mode');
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
  showingOriginal = false;
  message(analysisError, '');
  renderQueue();
  renderInspector();
}

function updateSettings() {
  const isClassification = task.value === 'classify';
  const isSegmentation = task.value === 'segment';
  const onlySpeed = isClassification && accuracyUnavailable;
  byId('task-hint').textContent = taskDescriptions[task.value];
  byId('mode-field').hidden = isSegmentation;
  mode.disabled = isSegmentation;
  mode.options[0].disabled = onlySpeed;
  mode.value = onlySpeed ? 'speed' : preferredMode;
  message(byId('mode-hint'), onlySpeed ? 'Speed is available. The Accuracy checkpoint is missing on this server.' : '');
  byId('thresholds').hidden = isClassification;
}

function renderInspector() {
  const entry = entries[activeIndex];
  const prediction = entry?.prediction;
  const classified = prediction?.task === 'classify';

  preview.hidden = !entry;
  byId('empty').hidden = !!entry;
  byId('view').hidden = !prediction || classified;
  byId('predictions').hidden = !prediction;
  run.disabled = running || !entries.length;
  run.textContent = running ? 'Analyzing…' : 'Run analysis';

  if (entry) {
    const annotated = prediction && !classified && !showingOriginal;
    preview.src = annotated ? 'data:image/png;base64,' + prediction.annotated_image_b64 : entry.url;
    preview.alt = (annotated ? 'Analysis result for ' : 'Preview of ') + entry.file.name;
  } else {
    preview.removeAttribute('src');
    preview.alt = '';
  }

  if (running) {
    status.textContent = entries.length === 1 ? 'Analyzing one image…' : 'Analyzing ' + entries.length + ' images…';
    return;
  }
  if (!prediction) {
    status.textContent = entry
      ? entry.file.name + ' · Ready to analyze'
      : 'Analysis results will appear below the preview.';
    return;
  }

  originalView.setAttribute('aria-pressed', String(showingOriginal));
  resultView.setAttribute('aria-pressed', String(!showingOriginal));
  status.textContent = entry.file.name + ' · Model time ' + batchTiming + ' ms for ' +
    (entries.length === 1 ? '1 image' : entries.length + ' images');
  byId('model').textContent = prediction.model_used;

  const download = byId('download');
  download.hidden = classified;
  if (!classified) {
    download.href = 'data:image/png;base64,' + prediction.annotated_image_b64;
    download.download = entry.file.name.replace(/\.[^.]+$/, '') + '-visionai.png';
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

  const data = new FormData(form);
  for (const { file } of entries) data.append('files', file);
  running = true;
  controls.disabled = true;
  invalidateResults();

  try {
    const response = await fetch('/api/v1/predict/batch', { method: 'POST', body: data });
    if (!response.ok) {
      message(analysisError, await responseError(response));
      return;
    }
    const batch = await response.json();
    if (batch.results?.length !== entries.length) {
      message(analysisError, 'Analysis returned an incomplete batch. Run it again.');
      return;
    }
    batchTiming = batch.inference_ms;
    batch.results.forEach((result, index) => {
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

updateSettings();

fetch('/health').then(async response => {
  if (!response.ok) return;
  const health = await response.json();
  accuracyUnavailable = health.models_unavailable?.includes('cls_accuracy') ?? false;
  updateSettings();
}).catch(() => {
  // The inference request reports any server error when the user runs a batch.
});
