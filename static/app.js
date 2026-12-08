/* Mejoras progresivas: los formularios también funcionan sin JavaScript. */
const fileInput = document.querySelector('#document');
const zone = document.querySelector('[data-dropzone]');
const fileStatus = document.querySelector('[data-file-status]');

function describeFile() {
  const file = fileInput?.files[0];
  if (!file) return;
  fileInput.setCustomValidity('');
  fileInput.removeAttribute('aria-invalid');
  if (file.size > 50 * 1024 * 1024) {
    fileInput.setCustomValidity('El PDF debe pesar 50 MB o menos.');
  } else if (!file.name.toLowerCase().endsWith('.pdf')) {
    fileInput.setCustomValidity('Selecciona un archivo con extensión .pdf.');
  }
  fileStatus.textContent = `${file.name} · ${(file.size / 1024 / 1024).toLocaleString('es', { maximumFractionDigits: 1 })} MB`;
  zone.classList.add('has-file');
}

fileInput?.addEventListener('change', describeFile);
if (zone && fileInput) {
  for (const eventName of ['dragenter', 'dragover']) {
    zone.addEventListener(eventName, (event) => {
      event.preventDefault();
      zone.classList.add('dragging');
    });
  }
  zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
  zone.addEventListener('drop', (event) => {
    event.preventDefault();
    zone.classList.remove('dragging');
    if (event.dataTransfer?.files.length) {
      try {
        fileInput.files = event.dataTransfer.files;
        describeFile();
      } catch {
        fileStatus.textContent = 'Usa el selector para elegir el PDF en este navegador.';
      }
    }
  });
}

for (const form of document.querySelectorAll('[data-analysis-form]')) {
  form.addEventListener('submit', () => {
    form.setAttribute('aria-busy', 'true');
    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    button.dataset.originalLabel = button.textContent;
    button.textContent = 'Analizando documento…';
    form.querySelector('[data-analysis-progress]').hidden = false;
  });
}

window.addEventListener('pageshow', () => {
  for (const form of document.querySelectorAll('[data-analysis-form]')) {
    form.removeAttribute('aria-busy');
    const button = form.querySelector('button[type="submit"]');
    button.disabled = false;
    if (button.dataset.originalLabel) button.textContent = button.dataset.originalLabel;
    form.querySelector('[data-analysis-progress]').hidden = true;
  }
});

document.querySelector('[data-error-summary]')?.focus();
for (const toggle of document.querySelectorAll('[data-password-toggle]')) {
  const password = document.getElementById(toggle.getAttribute('aria-controls'));
  if (!password) continue;
  toggle.hidden = false;
  toggle.addEventListener('click', () => {
    const show = password.type === 'password';
    password.type = show ? 'text' : 'password';
    toggle.setAttribute('aria-pressed', String(show));
    toggle.textContent = show ? 'Ocultar contraseña' : 'Mostrar contraseña';
  });
}
document.querySelector('[data-print]')?.addEventListener('click', () => window.print());

// Incluye la evidencia desplegable en la impresión y restaura después la vista.
let printDetails = [];
window.addEventListener('beforeprint', () => {
  printDetails = [...document.querySelectorAll('details:not([open])')];
  for (const detail of printDetails) detail.open = true;
});
window.addEventListener('afterprint', () => {
  for (const detail of printDetails) detail.open = false;
  printDetails = [];
});
