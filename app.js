'use strict';

const $ = id => document.getElementById(id);
const photos = [
  ['spaghetti', 'Спагетти'], ['pizza', 'Пицца'], ['rolls', 'Роллы'],
  ['pancakes', 'Панкейки'], ['burger', 'Бургер с картофелем']
].map(([file, name]) => ({
  name, url: 'assets/' + file + '.jpg', results: new Map()
}));
const modelOptions = Array.from($('model').options, option => ({
  option,
  label: option.text
}));
let installed = new Set();
let connection = '';
let busy = false;
let defaultPrompt = null;
const promptKey = 'recipe-bench.prompt.v1';
const editor = $('prompt');
const judge = $('judge');
const resultKey = () => JSON.stringify([$('model').value, editor.value]);
try { editor.value = localStorage.getItem(promptKey) ?? ''; } catch {}

function updatePrompt() {
  const isDefault = editor.value === defaultPrompt;
  $('reset-prompt').disabled = busy || defaultPrompt === null || isDefault;
  $('prompt-state').textContent = isDefault ? 'Исходный' : 'Изменён';
  try {
    if (isDefault) localStorage.removeItem(promptKey);
    else localStorage.setItem(promptKey, editor.value);
  } catch {
    $('prompt-state').textContent = 'Хранится только в этой вкладке';
  }
  display();
}
editor.oninput = updatePrompt;
$('reset-prompt').onclick = () => {
  editor.value = defaultPrompt;
  updatePrompt();
  editor.focus();
};

function base64Image(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

function addPhoto(photo, index) {
  $('photo').add(new Option((index + 1) + '. ' + photo.name, index));
}
photos.forEach(addPhoto);
const selectedPhoto = () => photos[$('photo').selectedIndex];

function statusText(message) {
  $('status').textContent = message;
  $('status').hidden = !message;
}

function display() {
  const photo = selectedPhoto();
  const model = $('model').value;
  const result = photo.results.get(resultKey());
  if ($('image').getAttribute('src') !== photo.url) $('image').src = photo.url;
  $('output').textContent = result?.text ?? '';
  $('output').scrollTop = 0;
  $('metrics').textContent = formatMetrics(result ?? {});
  $('run').disabled = busy || $('refresh').disabled || !installed.has(model) || !editor.value.trim();
  let notice = editor.value.trim() ? '' : 'Введите промпт для запуска модели.';
  if (result?.done_reason === 'length') notice = 'Достигнут лимит токенов. Ответ может быть неполным.';
  if (result && !result.text) notice = 'Модель вернула пустой ответ. Метрики запуска сохранены.';
  if (result?.recipe_judge_error) notice = [notice, result.recipe_judge_error].filter(Boolean).join(' ');
  statusText(connection || (installed.has(model) ? notice : 'Модель ' + model + ' недоступна на сервере.'));
}

function formatMetrics(r) {
  const number = n => n.toLocaleString('ru-RU', {maximumFractionDigits: 2});
  const time = ns => ns == null ? '—' : number(ns / 1e9) + ' с';
  const memory = bytes => bytes == null ? '—' : number(bytes / 2**30) + ' ГиБ';
  const speed = r.eval_count != null && r.eval_duration > 0
    ? number((r.decode_count ?? r.eval_count) * 1e9 / r.eval_duration) + ' ток/с' : '—';
  const metrics = [
    (r.memory_source ? 'Всего в Transformers: ' : 'Всего в Ollama: ') + time(r.total_duration),
    'Загрузка: ' + time(r.load_duration),
    'Генерация: ' + time(r.eval_duration),
    'Скорость: ' + speed,
    'Токенов: ' + (r.eval_count ?? '—'),
    (r.memory_source ? 'Память PyTorch: ' : 'Память модели: ') + memory(r.size),
    'Из неё на GPU: ' + memory(r.size_vram)
  ];
  if (r.recipe_correct === 0 || r.recipe_correct === 1) {
    metrics.push('DeepSeek: ' + r.recipe_correct);
  } else if (r.recipe_judge_error) {
    metrics.push('DeepSeek: —');
  }
  return metrics.join('   ·   ');
}

async function refresh() {
  $('refresh').disabled = true;
  $('run').disabled = true;
  const previous = $('model').value;
  installed.clear();
  if (location.protocol === 'file:') {
    connection = 'Для запуска моделей выполните python server.py в папке проекта и откройте http://127.0.0.1:8000.';
  } else {
    connection = 'Проверяем подключение к Ollama…';
    display();
    try {
      const promptResponse = await fetch('/api/prompt', {signal: AbortSignal.timeout(5000)});
      if (!promptResponse.ok) throw new Error();
      const settings = await promptResponse.json();
      $('judge-option').hidden = !settings.judge_available;
      if (!settings.judge_available) judge.checked = false;
      if (defaultPrompt === null) {
        defaultPrompt = settings.prompt;
        if (!editor.value) editor.value = defaultPrompt;
        updatePrompt();
      }
      const response = await fetch('/api/models', {signal: AbortSignal.timeout(20000)});
      if (!response.ok) throw new Error();
      const data = await response.json();
      installed = new Set(data.models);
      connection = '';
    } catch {
      connection = 'Нет связи с Ollama. Запустите Ollama и обновите список моделей.';
    }
  }
  for (const {option, label} of modelOptions) {
    option.text = label + (connection || installed.has(option.value) ? '' : ' (недоступна)');
  }
  const firstAvailable = modelOptions.find(({option}) => installed.has(option.value));
  $('model').value = installed.has(previous) ? previous : firstAvailable?.option.value ?? previous;
  $('refresh').disabled = false;
  display();
}

$('open').onclick = () => $('files').click();
$('files').onchange = e => {
  const start = photos.length;
  for (const file of e.target.files) {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 20 * 1024**2) continue;
    const photo = {name: file.name, url: URL.createObjectURL(file), file, results: new Map()};
    addPhoto(photo, photos.push(photo) - 1);
  }
  const skipped = photos.length - start < e.target.files.length;
  e.target.value = '';
  if (photos.length > start) $('photo').selectedIndex = start;
  display();
  if (skipped) statusText('Часть файлов пропущена. Поддерживаются JPEG, PNG и WebP до 20 МБ.');
};
$('image').onerror = () => statusText('Не удалось открыть фото.');
$('photo').onchange = $('model').onchange = display;
$('refresh').onclick = refresh;

async function evaluateRecipe(result, requestBody) {
  try {
    const response = await fetch('/api/judge', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...requestBody, recipe: result.text}),
      signal: AbortSignal.timeout(45000)
    });
    const data = await response.json();
    if (response.ok && (data.score === 0 || data.score === 1)) {
      result.recipe_correct = data.score;
      return;
    }
    result.recipe_judge_error = data.error || 'Не удалось получить оценку DeepSeek.';
  } catch {
    result.recipe_judge_error = 'Не удалось получить оценку DeepSeek.';
  }
}

$('run').onclick = async () => {
  const photo = selectedPhoto();
  const model = $('model').value;
  const prompt = editor.value;
  const key = resultKey();
  const shouldJudge = judge.checked && !$('judge-option').hidden;
  busy = true;
  for (const id of ['run','open','model','photo','refresh','prompt','reset-prompt','judge']) $(id).disabled = true;
  statusText('Выполняется запрос к ' + model + '…');
  $('output').textContent = '';
  $('metrics').textContent = formatMetrics({});
  let error;
  try {
    const image = photo.file || await (await fetch(photo.url)).blob();
    const requestBody = {prompt, image: await base64Image(image)};
    const response = await fetch('/api/generate?model=' + encodeURIComponent(model), {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(requestBody),
      signal: AbortSignal.timeout(310000)
    });
    const data = await response.json();
    if (response.ok) {
      photo.results.set(key, data);
      if (shouldJudge) {
        display();
        statusText('DeepSeek проверяет рецепт…');
        await evaluateRecipe(data, requestBody);
      }
    } else {
      error = data.error || 'Ошибка генерации.';
    }
  } catch {
    error = 'Не удалось получить ответ от локального сервера.';
  } finally {
    busy = false;
    for (const id of ['open','model','photo','refresh','prompt','judge']) $(id).disabled = false;
    updatePrompt();
    if (error) {
      statusText(error + (photo.results.has(key) ? ' Показан предыдущий результат.' : ''));
    }
  }
};

display();
refresh();
